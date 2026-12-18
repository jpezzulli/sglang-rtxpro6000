"""CPU-only tests for the saved Pennyroyal configuration and its entry points.

Run from anywhere with:  python3 scripts/pennyroyal/test_penny_config.py

Everything here uses temporary fixtures; no live caches, models, GPUs, Docker,
network, or package installs are touched.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "pennyroyal"
sys.path.insert(0, str(SCRIPTS))

import penny_config as pc  # noqa: E402

# Metadata shapes copied from the qualified checkpoints on the parent host.
NEXT_ARCH = {
    "architectures": ["Qwen4ExpForConditionalGeneration"],
    "model_type": "qwen4_exp",
    "text_config": {"model_type": "qwen4_exp_text"},
}
DENSE_ARCH = {
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "model_type": "qwen3_5",
    "text_config": {"model_type": "qwen3_5_text"},
}


def _decode_compose_scalar(text: str) -> str:
    """Undo docker compose's own YAML/quoting in `config` output.

    Compose re-escapes a literal $ as $$ and doubles apostrophes when it prints
    an environment value, which is output formatting rather than the stored
    value; the .env parse must still be the value we wrote.
    """
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        body = text[1:-1]
        if text[0] == "'":
            body = body.replace("''", "'")
        return body.replace("$$", "$")
    return text.replace("$$", "$")


def compose_command() -> list[str] | None:
    """Real Compose CLI when present; None when absent (no installs, no error).

    The parent host has no docker CLI at all, so a missing executable must
    mean 'unavailable' rather than an exception: FileNotFoundError marks the
    candidate dead and the search continues (docker compose, then the
    standalone docker-compose binary) before returning None, which makes the
    dependent tests skip cleanly there while the real renderer checks still
    run on hosts that have Compose.
    """
    for candidate in (["docker", "compose"], ["docker-compose"]):
        try:
            probe = subprocess.run(
                candidate + ["version"], capture_output=True, text=True, check=False
            )
        except (FileNotFoundError, OSError):
            continue
        if probe.returncode == 0:
            return candidate
    return None


# Shell variables the generated run.sh reads as fallbacks; a developer's own
# export must never change what a test expects the launch to be.
LAUNCH_ENV_KEYS = (
    "PENNYROYAL_IMAGE",
    "PENNYROYAL_STARTUP",
    "PENNYROYAL_NIXL_CONFIG",
    "PENNYROYAL_PORT",
    "PENNYROYAL_USER",
    "HOST_MODELS_ROOT",
    "HOST_CACHE_BASE",
    "HOST_NIXL_STORAGE_BASE",
    "NVIDIA_GPU",
    "TARGET_MODEL",
    "DRAFT_MODEL",
    "NIXL",
    "USER_ID",
    "GROUP_ID",
    "TP_SIZE",
    "PENNYROYAL_PROFILE",
    # run.sh forwards a caller-exported value into the container under a private
    # handoff name, so an ambient shell must not add that -e to the recorded argv.
    "PYTORCH_CUDA_ALLOC_CONF",
    # Same for the served-model alias (#169): the shipped template forwards a
    # nonempty export as one -e, so an ambient value must not rename a default
    # argv assertion.
    "SERVED_MODEL_NAME",
)


def docker_stub(directory: Path) -> tuple[Path, Path]:
    """A docker on PATH that records its argv instead of talking to a daemon."""
    capture = directory / f"docker-argv-{os.urandom(4).hex()}"
    bin_dir = directory / "bin"
    bin_dir.mkdir(exist_ok=True)
    stub = bin_dir / "docker"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        ': > "$DOCKER_CAPTURE"\n'
        'for argument in "$@"; do printf "%s\\n" "$argument" '
        '>> "$DOCKER_CAPTURE"; done\n'
    )
    stub.chmod(0o755)
    return bin_dir, capture


def make_executable(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    path.chmod(0o755)


def run_helper(directory: str | None = None, budget: str | None = None) -> dict:
    """Run the real shared launcher helper over one pair, as every launch path does.

    The helper is the contract the eight launch paths read, so parity with it is
    checked by running it rather than by re-reading its text.
    """
    import subprocess

    exports = []
    if directory is not None:
        exports.append(("PENNY_MM_PREPROCESS_CACHE_DIR", directory))
    if budget is not None:
        exports.append(("PENNY_MM_PREPROCESS_CACHE_SIZE_MB", budget))
    script = (
        "set -euo pipefail\n"
        f'source {str(ROOT / "configs" / "pennyroyal" / "mm-preprocess-cache.sh")!r}\n'
        + "".join(f"export {name}={value!r}\n" for name, value in exports).replace(
            "'", '"'
        )
        + "pennyroyal_mm_preprocess_cache_args\n"
        'printf "%s\\0" "${PENNY_MM_PREPROCESS_CACHE_ARGS[@]}"\n'
    )
    run = subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        check=False,
        env={
            key: value
            for key, value in os.environ.items()
            if key
            not in (
                "PENNY_MM_PREPROCESS_CACHE_DIR",
                "PENNY_MM_PREPROCESS_CACHE_SIZE_MB",
            )
        },
    )
    # An empty argv array still makes one printf pass, so the empty fields it
    # leaves behind are the absence of flags rather than a flag called "".
    payload = run.stdout.encode().split(b"\0")[:-1]
    return {
        "args": [item.decode() for item in payload if item],
        "failed": run.returncode != 0,
        "stderr": run.stderr,
    }


class FixtureMixin(unittest.TestCase):
    """One reusable layout: repo with stub recipes, venv, model dirs, caches."""

    def setUp(self) -> None:
        self._stack = context = __import__("contextlib").ExitStack()
        self.addCleanup(context.close)
        base = Path(self.mkdtemp())
        self.base = base
        self.repo = base / "repo"
        for recipe in pc.RECIPE_BY_PROFILE.values():
            stub = self.repo / "configs" / "pennyroyal" / recipe
            make_executable(stub, "#!/usr/bin/env bash\nexit 0\n")
        self.venv = base / "venv with space"
        make_executable(self.venv / "bin" / "sglang", "#!/usr/bin/env bash\nexit 0\n")
        make_executable(self.venv / "bin" / "python", "#!/usr/bin/env bash\nexit 0\n")
        self.models = base / "models root"
        self.next_model = self.models / "Flash Next [v1]"
        self.dense_model = self.models / "Qwen3.8-27B-FP8 (block)"
        self.draft_model = self.models / "DFlash2 $draft"
        self.custom_model = self.models / "custom-quant $'odd'"
        for directory, payload in (
            (self.next_model, NEXT_ARCH),
            (self.dense_model, DENSE_ARCH),
            (self.draft_model, DENSE_ARCH),
            (self.custom_model, {"architectures": ["CustomQuantForCausalLM"]}),
        ):
            directory.mkdir(parents=True)
            (directory / "config.json").write_text(json.dumps(payload))
        self.cache = base / "cache"
        self.nixl = base / "nixl"
        self.cache.mkdir()
        self.nixl.mkdir()
        self.config_path = base / "pennyroyal.env"

    def mkdtemp(self) -> Path:
        import tempfile

        return Path(
            self._stack.enter_context(
                tempfile.TemporaryDirectory(prefix="pennyroyal-test-")
            )
        )

    def native_env(self, **overrides: str) -> dict[str, str]:
        env = {
            "REPO_ROOT": str(self.repo),
            "VENV_PATH": str(self.venv),
            "TARGET_MODEL": str(self.next_model),
            "CACHE_BASE": str(self.cache),
            "NIXL_STORAGE_BASE": str(self.nixl),
        }
        env.update(
            {key: value for key, value in overrides.items() if value is not None}
        )
        for key, value in list(env.items()):
            if value == "":
                del env[key]
        return env

    def write_native_config(
        self, values: dict[str, str], profile: str = "next"
    ) -> Path:
        body = pc.serialize_env(
            [("basic", [(key, value) for key, value in values.items()])],
            header=(f"{pc.PROFILE_KEY}={pc.quote_value(profile)}",),
        )
        self.config_path.write_text(body)
        return self.config_path

    def native_plan(
        self,
        values: dict[str, str],
        profile: str = "next",
        environ: dict[str, str] | None = None,
    ) -> pc.Plan:
        path = self.write_native_config(values, profile=profile)
        config = pc.load_config("native", path, environ or {}, self.repo)
        return pc.build_plan("native", config, environ or {})

    def messages(self, plan: pc.Plan, level: str) -> str:
        return "\n".join(issue.message for issue in plan.issues if issue.level == level)


class ParsingTests(unittest.TestCase):
    def test_parses_as_data_without_shell_execution(self):
        parsed = pc.parse_env_text(
            "# comment\n"
            "PLAIN=value\n"
            "export EXPORTED=yes\n"
            "QUOTED='keep $HOME and #hash'\n"
            'DOLLAR="literal $VAR"\n'
            "TRAILING=value # inline comment\n"
        )
        self.assertEqual(parsed["PLAIN"], "value")
        self.assertEqual(parsed["EXPORTED"], "yes")
        self.assertEqual(parsed["QUOTED"], "keep $HOME and #hash")
        self.assertEqual(parsed["DOLLAR"], "literal $VAR")
        self.assertEqual(parsed["TRAILING"], "value")
        self.assertNotIn("comment", parsed)

    def test_invalid_syntax_and_duplicates_are_rejected(self):
        with self.assertRaises(pc.ConfigError):
            pc.parse_env_text("not_an_assignment")
        with self.assertRaises(pc.ConfigError):
            pc.parse_env_text("A=1\nA=2")
        with self.assertRaises(pc.ConfigError):
            pc.parse_env_text("9BAD=1")

    def test_a_malformed_line_is_refused_without_repeating_it(self):
        # The line a settings file refuses may be a credential with its '=' left
        # off, and a credential can sit left of the '=' too. The refusal keeps its
        # source, its 1-based line number and its reason, and loses the text. A
        # key the parser accepted is still named, because a name is not a secret.
        secret = "SENTINELserviceaccounttoken"
        for text, wanted in (
            (f"REPO_ROOT=/r\n{secret}\n", "cfg:2: expected KEY=value"),
            (f"REPO_ROOT=/r\n={secret}\n", "cfg:2: expected KEY=value"),
            (f"REPO_ROOT=/r\n {secret} \n", "cfg:2: expected KEY=value"),
            (f"REPO_ROOT=/r\n{secret}@=1\n", "cfg:2: invalid key"),
            (f"REPO_ROOT=/r\n9BAD={secret}\n", "cfg:2: invalid key"),
        ):
            with self.subTest(wanted=wanted, text=text):
                with self.assertRaises(pc.ConfigError) as caught:
                    pc.parse_env_text(text, "cfg")
                self.assertIn(wanted, str(caught.exception))
                self.assertNotIn(secret, str(caught.exception))
        with self.assertRaises(pc.ConfigError) as caught:
            pc.parse_env_text(f"A={secret}\nA=1\n", "cfg")
        self.assertIn("cfg:2: duplicate key: A", str(caught.exception))

    def test_quotes_and_dollars_survive_a_save_load_round_trip(self):
        values = {
            "SPACED_PATH": "/models/Flash Next [v1]",
            "DOLLAR": "/models/$cost $(whoami) 'quoted' `tick` group",
            "BACKSLASH": "C:\\path\\to",
            "HASH": "value # not a comment",
            "EMPTY": "",
        }
        body = pc.serialize_env([("", list(values.items()))])
        self.assertEqual(pc.parse_env_text(body), values)

    def test_apostrophe_values_survive_both_readers(self):
        values = {
            "AP": "it's a $5 [path] #1",
            "BS": "win C:\\path\\to",
            "DQ": 'quote " inside and $HOME',
        }
        body = pc.serialize_env([("", list(values.items()))])
        self.assertEqual(pc.parse_env_text(body), values)
        compose = compose_command()
        if compose is None:
            self.skipTest("docker compose CLI not installed on this host")
        import tempfile

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / ".env").write_text(body)
            (root / "docker-compose.yaml").write_text(
                "services:\n  p:\n    image: busybox\n    environment:\n"
                + "".join(f"      {k}: ${{{k}:-}}\n" for k in values)
            )
            env = {
                k: v for k, v in os.environ.items() if k not in values and k != "HOME"
            }
            env["HOME"] = "/SHOULD_NOT_APPEAR"
            run = subprocess.run(
                compose
                + [
                    "--env-file",
                    str(root / ".env"),
                    "-f",
                    str(root / "docker-compose.yaml"),
                    "config",
                ],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
        produced = {}
        for line in run.stdout.splitlines():
            stripped = line.strip()
            for key in values:
                if stripped.startswith(f"{key}: "):
                    produced[key] = _decode_compose_scalar(stripped[len(key) + 2 :])
        self.assertEqual(produced, values)

    def test_hicache_size_and_nixl_budget_labels_keep_their_units_apart(self):
        # The RAM (HiCache) knob is decimal GB (SGLang sizes the host pool at
        # size * 1e9 bytes), the NIXL knob is a GiB disk budget whose 0 means
        # 'no cap', and neither is the compiled-cache folder.
        specs = pc.specs_for("native")
        hicache = specs["PENNY_HICACHE_SIZE_GB"]
        nixl = specs["SGLANG_HICACHE_NIXL_MAX_CACHE_GB"]
        self.assertIn("1e9 bytes, not GiB", hicache.prompt)
        self.assertEqual(hicache.kind, "positive-int")
        self.assertIn("qualified default", hicache.description)
        self.assertIn("GiB", nixl.prompt)
        self.assertIn("unlimited", nixl.prompt)
        self.assertNotIn("HiCache", specs["CACHE_BASE"].prompt)
        self.assertNotIn("HiCache", specs["CACHE_BASE"].description)
        # Both cache-size knobs stay in the main wizard: the RAM tier is
        # user-chosen, not an advanced afterthought.
        self.assertFalse(hicache.advanced)
        self.assertFalse(nixl.advanced)
        # A positive integer is honored at any size; the documented junk is
        # rejected the same way the capacity knobs already are.
        for value in ("1", "2", "96", "1024"):
            self.assertEqual(pc.validate_value(hicache, value, "t"), value)
        for bad in ("0", "-1", "1.5", "32abc", " 4"):
            with self.assertRaises(pc.ConfigError):
                pc.validate_value(hicache, bad, "t")
        # The NIXL budget keeps accepting a small decimal and 0.
        for value in ("0", "0.5", "200"):
            self.assertEqual(pc.validate_value(nixl, value, "t"), value)

    def test_validation_accepts_documented_forms(self):
        specs = pc.specs_for("native")
        self.assertEqual(
            pc.validate_value(specs["SGLANG_SM120_ONLINE_MXFP8"], "YES", "t"), "true"
        )
        # Blank/auto is the default now: the KeySpec must not materialize a
        # false for operators who never chose anything (legacy saved true/false
        # values keep the same Boolean normalization and validation).
        self.assertEqual(specs["SGLANG_SM120_ONLINE_MXFP8"].default, "")
        self.assertEqual(
            pc.validate_value(specs["SGLANG_SM120_ONLINE_MXFP8"], "", "t"), ""
        )
        self.assertEqual(
            pc.validate_value(specs["SGLANG_MM_PREPROCESS_DEVICE"], "cuda:1", "t"),
            "cuda:1",
        )
        for bad in ("cuda", "gpu0", "cuda:x"):
            with self.assertRaises(pc.ConfigError):
                pc.validate_value(specs["SGLANG_MM_PREPROCESS_DEVICE"], bad, "t")
        for bad in ("0", "-1", "abc", "1.5"):
            with self.assertRaises(pc.ConfigError):
                pc.validate_value(specs["MAX_RUNNING_REQUESTS"], bad, "t")
        self.assertEqual(
            pc.validate_value(
                pc.specs_for("native")["SGLANG_HICACHE_NIXL_MAX_CACHE_GB"], "0.5", "t"
            ),
            "0.5",
        )
        for bad in ("-1", "12abc"):
            with self.assertRaises(pc.ConfigError):
                pc.validate_value(
                    pc.specs_for("native")["SGLANG_HICACHE_NIXL_MAX_CACHE_GB"], bad, "t"
                )


class HiCacheSizePlanTests(FixtureMixin):
    """The chosen RAM cache size reaches the recipe without touching anything
    else: an unset key keeps the profile's qualified literal, and the saved
    blank keeps suppressing an inherited value instead of inventing a default.
    """

    def summary_has(self, plan: pc.Plan, prefix: str) -> str:
        return "\n".join(line for line in plan.summary if line.startswith(prefix))

    def test_unset_size_leaves_the_recipe_default_alone_per_profile(self):
        for profile, default in (("next", "32"), ("next-plain", "32"), ("27b", "96")):
            with self.subTest(profile=profile):
                dense = profile == "27b"
                plan = self.native_plan(
                    self.native_env(
                        TARGET_MODEL=str(
                            self.dense_model if dense else self.next_model
                        ),
                        DRAFT_MODEL=str(self.draft_model) if dense else None,
                    ),
                    profile=profile,
                )
                self.assertEqual(plan.errors, [])
                # Nothing is exported: the recipe's own literal still decides.
                self.assertNotIn("PENNY_HICACHE_SIZE_GB", plan.env)
                self.assertTrue(
                    self.summary_has(
                        plan, f"RAM cache (HiCache): {default} GB as " f"--hicache-size"
                    )
                )

    def test_explicit_small_size_is_exported_and_reported(self):
        for size in ("1", "2"):
            with self.subTest(size=size):
                plan = self.native_plan(
                    {**self.native_env(), "PENNY_HICACHE_SIZE_GB": size}
                )
                self.assertEqual(plan.errors, [])
                self.assertEqual(plan.env["PENNY_HICACHE_SIZE_GB"], size)
                self.assertTrue(
                    self.summary_has(
                        plan, f"RAM cache (HiCache): {size} GB as --hicache-size"
                    )
                )
                # The environment is the only plumbing: the recipe path and its
                # argv stay exactly what they were.
                self.assertEqual(Path(plan.argv[0]).name, "serve-flash-next-frspec.sh")

    def test_saved_blank_resets_to_the_recipe_default_and_still_suppresses(self):
        # Blank means 'the recipe decides': no utility default exists, so the
        # exported value is the empty string and the recipe's own
        # ${PENNY_HICACHE_SIZE_GB:-32} fires — while an ambient 8 cannot leak
        # past the saved blank.
        plan = self.native_plan(
            {**self.native_env(), "PENNY_HICACHE_SIZE_GB": ""},
            environ={"PENNY_HICACHE_SIZE_GB": "8"},
        )
        self.assertEqual(plan.env["PENNY_HICACHE_SIZE_GB"], "")
        self.assertIn("blank", plan.origins["PENNY_HICACHE_SIZE_GB"])
        self.assertEqual(self.messages(plan, "error"), "")
        self.assertTrue(
            self.summary_has(plan, "RAM cache (HiCache): 32 GB as --hicache-size")
        )

    def test_ambient_small_size_reaches_the_recipe_when_not_saved(self):
        plan = self.native_plan(
            self.native_env(), environ={"PENNY_HICACHE_SIZE_GB": "2"}
        )
        self.assertEqual(plan.env["PENNY_HICACHE_SIZE_GB"], "2")
        self.assertEqual(plan.origins["PENNY_HICACHE_SIZE_GB"], "inherited environment")

    def test_container_passes_the_size_as_one_more_environment_value(self):
        # The Compose file only gains a pass-through: its own default stays
        # empty so the recipe's qualified literal still answers when the
        # operator chose nothing, and no mount, port, or image setting moves.
        compose_text = (ROOT / pc.COMPOSE_RELPATH).read_text()
        self.assertIn(
            "PENNY_HICACHE_SIZE_GB: ${PENNY_HICACHE_SIZE_GB:-}\n", compose_text
        )
        self.assertIn(
            "SGLANG_HICACHE_NIXL_MAX_CACHE_GB: "
            "${SGLANG_HICACHE_NIXL_MAX_CACHE_GB:-0}",
            compose_text,
        )
        self.assertNotIn("version:", compose_text)
        compose_dir = self.repo / "docker" / "pennyroyal"
        compose_dir.mkdir(parents=True, exist_ok=True)
        (compose_dir / "compose.yaml").write_text(compose_text)
        env_file = compose_dir / ".env"
        (self.base / "hm").mkdir()
        values = {
            "HOST_MODELS_ROOT": str(self.base / "hm"),
            "HOST_CACHE_BASE": str(self.cache),
            "HOST_NIXL_STORAGE_BASE": str(self.nixl),
            "PENNY_HICACHE_SIZE_GB": "2",
        }
        env_file.write_text(
            pc.serialize_env(
                [("", sorted(values.items()))], header=(f"{pc.PROFILE_KEY}=next",)
            )
        )
        # The fixture repo needs the shipped examples to generate from.
        (compose_dir / "launch").symlink_to(ROOT / pc.LAUNCH_RELPATH)
        config = pc.load_config("container", env_file, {}, self.repo)
        plan = pc.build_plan("container", config, {}, repo_root=self.repo)
        self.assertEqual(plan.env["PENNY_HICACHE_SIZE_GB"], "2")
        self.assertEqual(plan.forced_env["PENNY_HICACHE_SIZE_GB"], "2")
        # The size is a line in the operator's own startup file, not an
        # environment variable the container has to be told about.
        startup = dict(pc.container_launch_files(plan))[
            plan.launch_dir / "config" / "start-flash-next-frspec.sh"
        ]
        self.assertIn("\nHICACHE_SIZE_GB=2\n", startup)
        self.assertNotIn("PENNY_HICACHE_SIZE_GB", " ".join(plan.argv))
        self.assertTrue(
            self.summary_has(plan, "RAM cache (HiCache): 2 GB as --hicache-size")
        )


class RecipeHiCacheSizeTests(unittest.TestCase):
    """The shipped recipes read the chosen size and reject unusable ones.

    Only the guard block and the launch block run (bash, no GPU, no model, no
    install): an unset or blank choice must keep the profile's qualified
    literal, which is what the launch argv contained before this knob existed.
    """

    RECIPES = {
        "serve-flash-next.sh": "32",
        "serve-flash-next-frspec.sh": "32",
        "serve-qwen38-27b-dflash2.sh": "96",
    }

    def source(self, recipe: str) -> str:
        return (ROOT / "configs" / "pennyroyal" / recipe).read_text()

    def guard_block(self, recipe: str) -> str:
        lines = self.source(recipe).splitlines()
        start = next(
            (
                index
                for index, line in enumerate(lines)
                if line.startswith("HICACHE_SIZE_GB=")
            ),
            None,
        )
        if start is None:
            raise AssertionError(f"no HiCache size guard in {recipe}")
        end = next(index for index in range(start, len(lines)) if lines[index] == "fi")
        return "\n".join(lines[start : end + 1]) + "\n"

    def run_guard(self, block: str, value: str | None) -> subprocess.CompletedProcess:
        env = {
            key: item
            for key, item in os.environ.items()
            if key != "PENNY_HICACHE_SIZE_GB"
        }
        if value is not None:
            env["PENNY_HICACHE_SIZE_GB"] = value
        return subprocess.run(
            [
                "bash",
                "-c",
                f"set -euo pipefail\n{block}" 'printf "%s\\n" "$HICACHE_SIZE_GB"',
            ],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )

    def test_unset_keeps_the_profile_literal_and_a_choice_is_honored(self):
        for recipe, qualified in self.RECIPES.items():
            with self.subTest(recipe=recipe):
                block = self.guard_block(recipe)
                self.assertIn(f'"${{PENNY_HICACHE_SIZE_GB:-{qualified}}}"', block)
                for value, expected in (
                    (None, qualified),
                    ("", qualified),
                    ("1", "1"),
                    ("2", "2"),
                    ("512", "512"),
                ):
                    run = self.run_guard(block, value)
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertEqual(run.stdout.strip(), expected)

    def test_invalid_sizes_fail_before_the_recipe_starts(self):
        for recipe in self.RECIPES:
            with self.subTest(recipe=recipe):
                block = self.guard_block(recipe)
                for bad in ("0", "-1", "1.5", "two", "32 --hicache-ratio 4"):
                    run = self.run_guard(block, bad)
                    self.assertNotEqual(run.returncode, 0)
                    self.assertIn("must be a positive integer", run.stderr)

    # The scalars the final launch block still expands, so the real block can
    # run against a capturing stub sglang (same fixture idea the startup
    # summary tests use: bash only, nothing installed, no GPU, no model).
    LAUNCH_SCALARS = {
        "SCRIPT_DIR": str(ROOT / "configs" / "pennyroyal"),
        "TARGET_MODEL": "/models/target model [v1]",
        "DRAFT_MODEL": "/models/draft model (small)",
        "TP_SIZE": "1",
        "COMPUTE_DTYPE": "bfloat16",
        "KV_DTYPE": "fp8_e4m3",
        "TARGET_KV_DTYPE": "fp8_e4m3",
        "DRAFT_KV_DTYPE": "fp8_e5m2",
        "CONTEXT_LENGTH": "524288",
        "TARGET_OVERRIDES": '{"path":"target value"}',
        "DRAFT_OVERRIDES": '{"path":"draft value"}',
        "PAGE_SIZE": "64",
        "PREFILL_CHUNK_SIZE": "4096",
        "MAMBA_SSM_DTYPE": "bfloat16",
        "MAMBA_CONV_DTYPE": "bfloat16",
        "MAMBA_TRACK_INTERVAL": "64",
        "MAX_MAMBA_CACHE_SIZE": "24",
        "MAX_RUNNING_REQUESTS": "4",
        # The integrated release sources the default from reasoning-effort.sh.
        "DEFAULT_CHAT_TEMPLATE_KWARGS": '{"enable_thinking":true,"preserve_thinking":true,"reasoning_effort":"medium"}',
        "NIXL_CONFIG": "/configs/NIXL config [qualified].toml",
        "CHAT_TEMPLATE": "/templates/chat template (tools).jinja",
        "IMAGE_PROCESSOR_BACKEND": "pil",
        "TOKEN_MAP": "/maps/token map [FR Spec].pt",
        "ADAPTIVE_CONFIG": "/configs/adaptive policy [approved].json",
        # The launch width comes from configs/pennyroyal/mtp-policy.sh, which the
        # extracted block cannot source; the fixture supplies one wider policy's
        # values so the block expands, and which policy a no-choice launch picks
        # (and the widths each one carries) is covered in
        # MTPPolicySelectionTests below.
        "PENNY_MTP_SPEC_STEPS": "7",
        "PENNY_MTP_DRAFT_TOKENS": "8",
        "DRAFT_TOKENS": "8",
        "DRAFT_WINDOW_SIZE": "2048",
        "PLE_NAMESPACE_ARGS": "",
    }

    def launch_argv(self, recipe: str, chosen: str | None) -> tuple[list[str], str]:
        source = self.source(recipe).splitlines()
        start = next(
            index
            for index, line in enumerate(source)
            if line.startswith("launch_args=(serve")
        )
        block = "\n".join(source[start:])
        # Drop the summary source/exec tail and print the array instead, so a
        # stub binary is never needed and nothing is executed. The FR-Spec recipe
        # execs its launcher, which takes its own flags ahead of the '--' that
        # starts this same array (the launcher contract itself is pinned in
        # scripts/pennyroyal/test_frspec_launch.py), so that line stands for the
        # launch array too.
        block = block.replace('source "$SCRIPT_DIR/startup-summary.sh"\n', "")
        launcher_exec = (
            'exec "$PYTHON" "$FRSPEC_LAUNCHER" "${LAUNCHER_ARGS[@]}" '
            '-- "${launch_args[@]}"'
        )
        expected_exec = (
            launcher_exec
            if recipe == "serve-flash-next-frspec.sh"
            else 'exec "$SGLANG_EXE" "${launch_args[@]}"'
        )
        self.assertIn(expected_exec, block)
        block = block.replace(
            expected_exec,
            "printf '%s\\0' \"${launch_args[@]}\"",
        )
        lines = ["set -euo pipefail", "pennyroyal_startup_summary() { :; }"]
        lines.extend(
            f"{name}={shlex.quote(value)}"
            for name, value in self.LAUNCH_SCALARS.items()
        )
        lines.append("TOKEN_CAP_ARGS=(--max-total-tokens 824384)")
        lines.append("PLE_ARGS=(--ple-offload-embedding)")
        # The FR-Spec block expands the launcher's own flag array; the values are
        # the launcher's contract, not this launch line, so the fixture states the
        # default entry the recipe builds before it adds the namespace group.
        lines.append('LAUNCHER_ARGS=(--tp-size "$TP_SIZE")')
        # The FR-Spec block selects its target MoE runner and its static memory
        # fraction from TP_SIZE through the real shared helper, exactly as the recipe
        # does, profile claim and all; bind them the same way (bash
        # only, nothing executed) so the extracted launch_args array expands under
        # set -u. It is harmless for the plain/27B blocks, which never reference it,
        # and derives the same value the recipe would, so the fixture cannot drift
        # from the helper. The independent full-path TP1/TP2 coverage stays in
        # test_prebuilt_container_launch.py.
        lines.append('source "$SCRIPT_DIR/qfn-execution.sh"')
        lines.append('pennyroyal_frspec_moe_runner "$TP_SIZE" frspec')
        lines.append('pennyroyal_frspec_mem_fraction "$TP_SIZE"')
        if chosen is not None:
            lines.append(f"HICACHE_SIZE_GB={shlex.quote(chosen)}")
        else:
            # No choice at all: the recipe's own guard must produce the
            # qualified literal (the environment below never defines it).
            lines.extend(self.guard_block(recipe).splitlines())
        lines.append(block)
        run = subprocess.run(
            ["bash"],
            input="\n".join(lines) + "\n",
            capture_output=True,
            text=True,
            check=False,
            env={
                key: value
                for key, value in os.environ.items()
                if key != "PENNY_HICACHE_SIZE_GB"
            },
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        argv = [item for item in run.stdout.split("\0") if item]
        return argv, run.stdout

    def test_explicit_size_reaches_the_actual_flag_without_moving_anything(self):
        # The acceptance pair: unset keeps the qualified literal in the argv we
        # really build, and a chosen 1 GB / 2 GB reaches --hicache-size while
        # every other argument keeps its exact place.
        for recipe, qualified in self.RECIPES.items():
            with self.subTest(recipe=recipe):
                base_argv, _ = self.launch_argv(recipe, None)
                self.assertEqual(
                    base_argv[base_argv.index("--hicache-size") + 1], qualified
                )
                self.assertIn("--enable-hierarchical-cache", base_argv)
                for size in ("1", "2"):
                    argv, _ = self.launch_argv(recipe, size)
                    at = argv.index("--hicache-size")
                    self.assertNotEqual(at, -1)
                    self.assertEqual(argv[at + 1], size)
                    # Only that one slot differs from the untouched argv.
                    self.assertEqual(
                        argv[: at + 1] + [qualified] + argv[at + 2 :], base_argv
                    )

    def test_only_the_hicache_flag_reads_the_new_variable(self):
        # Every other launch flag keeps its literal: the diff is the size and
        # nothing else, so hierarchy/NIXL/speculation/backend defaults are
        # untouched and no cache mode or off switch appeared.
        for recipe in self.RECIPES:
            with self.subTest(recipe=recipe):
                source = self.source(recipe)
                self.assertIn('--hicache-size "$HICACHE_SIZE_GB"', source)
                self.assertNotIn("--hicache-size 32", source)
                self.assertNotIn("--hicache-size 96", source)
                self.assertIn("--enable-hierarchical-cache", source)
                self.assertIn("--hicache-storage-backend nixl", source)
                # The chosen size is read into one local and used once: the
                # guard reads the environment exactly once and only the flag
                # consumes the local, so no other flag can drift with it.
                self.assertEqual(
                    len(re.findall(r"(?<!PENNY_)HICACHE_SIZE_GB(?![A-Z])", source)), 4
                )
                self.assertIn(
                    '  echo "PENNY_HICACHE_SIZE_GB must be a positive '
                    "integer number of GB",
                    source,
                )


class DiscoveryTests(FixtureMixin):
    def test_explicit_config_wins_over_environment_and_default(self):
        explicit = self.base / "explicit.env"
        with mock.patch.dict(os.environ, {"PENNYROYAL_CONFIG": "/tmp/from-env"}):
            found, origin = pc.discover_config_path(
                "native", {"PENNYROYAL_CONFIG": "/tmp/from-env"}, self.repo, explicit
            )
        self.assertEqual((found, origin), (explicit, "--config"))
        found, origin = pc.discover_config_path(
            "native", {"PENNYROYAL_CONFIG": "/tmp/from-env"}, self.repo
        )
        self.assertEqual((str(found), origin), ("/tmp/from-env", "PENNYROYAL_CONFIG"))
        found, origin = pc.discover_config_path("native", {}, self.repo)
        self.assertEqual(origin, "default location")
        self.assertEqual(found.name, "pennyroyal.env")
        container, _ = pc.discover_config_path("container", {}, self.repo)
        # The configurator's own saved file, not the manual Compose .env: the
        # generated launch files carry the settings themselves, so nothing has
        # to read this file when the container starts.
        self.assertEqual(container, Path.home() / pc.CONTAINER_CONFIG_RELPATH)
        self.assertNotIn("compose.yaml", str(container))
        self.assertEqual(
            pc.default_config_path("container", self.repo, home=Path("/fixture-home")),
            Path("/fixture-home/.config/pennyroyal" "/pennyroyal-container.env"),
        )

    def test_missing_file_uses_defaults_instead_of_failing(self):
        config = pc.load_config("native", self.base / "nope.env", {}, self.repo)
        # New setups default to the maintained native-MTP FR-Spec profile.
        self.assertEqual(config.profile, "next")
        self.assertEqual(config.values, {})

    def test_unknown_profile_is_rejected(self):
        with self.assertRaises(pc.ConfigError):
            pc.validate_profile("27b-pro-max", "native")
        self.assertEqual(pc.validate_profile("container:27b", "container"), "27b")


def runtime_max_cache_gb_parser():
    """The ACTUAL runtime budget parser, loaded without sglang's heavy deps.

    python/.../nixl_utils.py imports sglang (orjson etc.), which a no-install
    CPU test must not require, so extract just this pure function from the
    shipped source and execute it. This keeps the assertion honest: plan
    values are judged by the code the server really uses, not a lookalike.
    """
    source = (
        ROOT / "python/sglang/srt/mem_cache/storage/nixl" / "nixl_utils.py"
    ).read_text()
    tree = ast.parse(source)
    fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_parse_max_cache_gb"
    )
    from typing import Any  # stdlib; satisfies the function's own annotations

    namespace = {"math": math, "Any": Any}
    exec(
        compile(ast.Module(body=[fn], type_ignores=[]), "nixl_utils.py", "exec"),
        namespace,
    )
    return namespace["_parse_max_cache_gb"]


class NativePlanTests(FixtureMixin):
    def test_plan_uses_saved_values_and_recipe_path(self):
        plan = self.native_plan(self.native_env(GPU="1"))
        self.assertEqual(
            plan.argv,
            [str(self.repo / "configs/pennyroyal/" "serve-flash-next-frspec.sh")],
        )
        self.assertEqual(plan.env["CUDA_VISIBLE_DEVICES"], "1")
        self.assertEqual(plan.env["TARGET_MODEL"], str(self.next_model))
        self.assertEqual(plan.env["CACHE_BASE"], str(self.cache))
        self.assertEqual(plan.errors, [])
        self.assertIn("profile: next", plan.summary[1])

    def test_saved_file_wins_over_inherited_environment(self):
        plan = self.native_plan(
            self.native_env(),
            environ={"TARGET_MODEL": "/ambient/model", "MAX_RUNNING_REQUESTS": "9"},
        )
        self.assertEqual(plan.env["TARGET_MODEL"], str(self.next_model))
        self.assertEqual(plan.origins["TARGET_MODEL"], "saved file")
        # Unset recipe-specific keys fall through to the inherited environment.
        self.assertEqual(plan.env["MAX_RUNNING_REQUESTS"], "9")
        self.assertEqual(plan.origins["MAX_RUNNING_REQUESTS"], "inherited environment")

    def test_online_fp8_default_is_automatic_not_a_materialized_opt_out(self):
        # Fresh/default launches save nothing about the kernel path: the plan
        # must not manufacture an opt-out the operator never chose.
        plan = self.native_plan(self.native_env())
        self.assertNotIn("SGLANG_SM120_ONLINE_MXFP8", plan.env)
        self.assertEqual(plan.origins["SGLANG_SM120_ONLINE_MXFP8"], "not set")
        # Saved explicit values propagate unchanged (private escape hatch).
        plan = self.native_plan(
            {**self.native_env(), "SGLANG_SM120_ONLINE_MXFP8": "false"}
        )
        self.assertEqual(plan.env["SGLANG_SM120_ONLINE_MXFP8"], "false")
        plan = self.native_plan(
            {**self.native_env(), "SGLANG_SM120_ONLINE_MXFP8": "true"}
        )
        self.assertEqual(plan.env["SGLANG_SM120_ONLINE_MXFP8"], "true")
        # A saved blank is a decision meaning automatic: it suppresses an
        # inherited value and exports the empty string, never a false.
        plan = self.native_plan(
            {**self.native_env(), "SGLANG_SM120_ONLINE_MXFP8": ""},
            environ={"SGLANG_SM120_ONLINE_MXFP8": "false"},
        )
        self.assertEqual(plan.env["SGLANG_SM120_ONLINE_MXFP8"], "")
        # Unset with an inherited explicit choice still forwards that choice.
        plan = self.native_plan(
            self.native_env(), environ={"SGLANG_SM120_ONLINE_MXFP8": "false"}
        )
        self.assertEqual(plan.env["SGLANG_SM120_ONLINE_MXFP8"], "false")

    def test_the_optional_grafana_live_pair_is_carried_not_invented(self):
        # Two settings nobody has to answer: absent exports neither, a saved pair
        # travels whole to the recipe environment, and saved blanks are the way
        # back to off even against a shell that still carries the pair. Neither
        # half is ever opened here, so a destination with no credential file is
        # refused by name instead of leaving the operator a 403 to interpret.
        url = "wss://grafana.example.org/api/live/push/pennyroyal"
        # A real file with a real-looking secret in it, so the check that the
        # contents stay put has something to look for.
        token = self.base / "grafana-live.token"
        token.write_text("gglc_SENTINELcontents\n")
        pair = {
            pc.GRAFANA_LIVE_URL_KEY: url,
            pc.GRAFANA_LIVE_TOKEN_FILE_KEY: str(token),
        }

        plain = self.native_plan(self.native_env())
        self.assertEqual(plain.errors, [])
        for name in pc.GRAFANA_LIVE_KEYS:
            self.assertNotIn(name, plain.env)
        self.assertIn("Grafana Live: off", "\n".join(plain.summary))

        saved = self.native_plan({**self.native_env(), **pair})
        self.assertEqual(saved.errors, [])
        self.assertEqual(saved.env[pc.GRAFANA_LIVE_URL_KEY], url)
        self.assertEqual(saved.env[pc.GRAFANA_LIVE_TOKEN_FILE_KEY], str(token))
        summary = "\n".join(saved.summary)
        self.assertIn(f"Grafana Live: configured to push to {url}", summary)
        self.assertIn("token itself stays out", summary)
        # Carried, never read: the secret is nowhere in what this plan reports or
        # exports, and a path with no file at all is still no error here (in a
        # container the path is not even on this filesystem).
        self.assertNotIn("SENTINELcontents", summary)
        self.assertNotIn("SENTINELcontents", repr(saved.env))

        # Round trip: the same bytes the save writes are what the launcher reads.
        body = pc.serialize_env([("", sorted(pair.items()))])
        self.assertIn(f"{pc.GRAFANA_LIVE_URL_KEY}={url}", body)
        self.assertNotIn("SENTINELcontents", body)
        self.assertEqual(pc.parse_env_text(body), pair)

        inherited = self.native_plan(self.native_env(), environ=pair)
        self.assertEqual(inherited.env[pc.GRAFANA_LIVE_URL_KEY], url)
        self.assertEqual(inherited.env[pc.GRAFANA_LIVE_TOKEN_FILE_KEY], str(token))
        self.assertEqual(
            inherited.origins[pc.GRAFANA_LIVE_URL_KEY], "inherited environment"
        )

        cleared = self.native_plan(
            {
                **self.native_env(),
                pc.GRAFANA_LIVE_URL_KEY: "",
                pc.GRAFANA_LIVE_TOKEN_FILE_KEY: "",
            },
            environ=pair,
        )
        self.assertEqual(cleared.errors, [])
        self.assertEqual(cleared.env[pc.GRAFANA_LIVE_URL_KEY], "")
        self.assertEqual(cleared.env[pc.GRAFANA_LIVE_TOKEN_FILE_KEY], "")
        self.assertIn("Grafana Live: off", "\n".join(cleared.summary))

        half = self.native_plan({**self.native_env(), pc.GRAFANA_LIVE_URL_KEY: url})
        self.assertIn(
            f"{pc.GRAFANA_LIVE_URL_KEY} needs {pc.GRAFANA_LIVE_TOKEN_FILE_KEY}",
            self.messages(half, "error"),
        )
        self.assertEqual(
            [issue.key for issue in half.errors], [pc.GRAFANA_LIVE_TOKEN_FILE_KEY]
        )
        # Not something 'save anyway' can settle: the launch this describes fails
        # at the first push, so the wizard has to repair it or write nothing.
        self.assertEqual([issue.overridable for issue in half.errors], [False])
        self.assertIn("refused, nothing forwarded", "\n".join(half.summary))
        # The other half is dead weight rather than a broken launch: with no
        # destination the publisher never starts, so it is a warning and a plan.
        stray = self.native_plan({**self.native_env(), **pair})
        self.assertEqual(stray.errors, [])
        self.assertIn("Grafana Live: configured", "\n".join(stray.summary))
        stray = self.native_plan(
            {**self.native_env(), pc.GRAFANA_LIVE_TOKEN_FILE_KEY: str(token)}
        )
        self.assertEqual(stray.errors, [])
        self.assertIn(
            f"{pc.GRAFANA_LIVE_TOKEN_FILE_KEY} is set with no",
            self.messages(stray, "warn"),
        )
        self.assertIn("Grafana Live: off", "\n".join(stray.summary))

    def test_a_shell_value_that_was_never_validated_is_dropped_not_echoed(self):
        # A saved value is refused when the file is read, but the caller's shell
        # gets no such pass: the pair is checked again here, before the summary,
        # before any generated file, and before anything is saved. And a value
        # refused is never repeated, because the likely mistake is the secret.
        secret = "SENTINELfromtheshell"
        ambient = {
            pc.GRAFANA_LIVE_URL_KEY: f"wss://user:{secret}@host/api/live/push/x",
            pc.GRAFANA_LIVE_TOKEN_FILE_KEY: secret,
        }
        plan = self.native_plan(self.native_env(), environ=ambient)
        self.assertEqual(
            sorted(issue.key for issue in plan.errors), sorted(pc.GRAFANA_LIVE_KEYS)
        )
        for name in pc.GRAFANA_LIVE_KEYS:
            self.assertEqual(plan.env[name], "")
        text = self.messages(plan, "error") + "\n".join(plan.summary)
        self.assertNotIn(secret, text)
        self.assertIn("refused, nothing forwarded", "\n".join(plan.summary))
        # And one good half with one refused half is a refusal, not a forward.
        mixed = self.native_plan(
            {**self.native_env(), pc.GRAFANA_LIVE_URL_KEY: "wss://h/api/live/push/x"},
            environ={pc.GRAFANA_LIVE_TOKEN_FILE_KEY: secret},
        )
        self.assertEqual(
            [issue.key for issue in mixed.errors], [pc.GRAFANA_LIVE_TOKEN_FILE_KEY]
        )
        self.assertNotIn(secret, self.messages(mixed, "error"))

    def test_saved_blank_quota_resets_to_the_documented_zero(self):
        # The runtime reads SGLANG_HICACHE_NIXL_MAX_CACHE_GB through an
        # EnvStr-style scalar: unlike the shell's ${VAR:-default}, an exported
        # empty value reaches _parse_max_cache_gb('') and raises. So a saved
        # blank for a key we document must export the ACTUAL default (0),
        # never the raw empty string — while the file keeps the blank.
        parse = runtime_max_cache_gb_parser()
        self.assertRaises(ValueError, parse, "", "SGLANG_HICACHE_NIXL_MAX_CACHE_GB")
        values = self.native_env()
        values["SGLANG_HICACHE_NIXL_MAX_CACHE_GB"] = ""
        plan = self.native_plan(
            values, environ={"SGLANG_HICACHE_NIXL_MAX_CACHE_GB": "200"}
        )
        self.assertEqual(plan.env["SGLANG_HICACHE_NIXL_MAX_CACHE_GB"], "0")
        self.assertEqual(plan.config.values["SGLANG_HICACHE_NIXL_MAX_CACHE_GB"], "")
        self.assertIn(
            "reset to documented default",
            plan.origins["SGLANG_HICACHE_NIXL_MAX_CACHE_GB"],
        )
        self.assertEqual(
            parse(
                plan.env["SGLANG_HICACHE_NIXL_MAX_CACHE_GB"],
                "SGLANG_HICACHE_NIXL_MAX_CACHE_GB",
            ),
            0.0,
        )
        self.assertEqual(self.messages(plan, "error"), "")
        # Absent still inherits: ambient 200 reaches the real parser intact.
        plan = self.native_plan(
            self.native_env(), environ={"SGLANG_HICACHE_NIXL_MAX_CACHE_GB": "200"}
        )
        self.assertEqual(plan.env["SGLANG_HICACHE_NIXL_MAX_CACHE_GB"], "200")
        self.assertEqual(
            parse(
                plan.env["SGLANG_HICACHE_NIXL_MAX_CACHE_GB"],
                "SGLANG_HICACHE_NIXL_MAX_CACHE_GB",
            ),
            200.0,
        )
        # A saved nonblank value is untouched by the reset logic.
        values = self.native_env()
        values["SGLANG_HICACHE_NIXL_MAX_CACHE_GB"] = "12"
        plan = self.native_plan(
            values, environ={"SGLANG_HICACHE_NIXL_MAX_CACHE_GB": "200"}
        )
        self.assertEqual(plan.env["SGLANG_HICACHE_NIXL_MAX_CACHE_GB"], "12")

    def test_every_zero_spelling_of_the_nixl_budget_reads_as_no_cap(self):
        # Accepted zero spellings are the same unlimited budget to the runtime
        # parser, so the summary must never call any of them a GiB cap. A value
        # that is not a number at all (hand-edited input) must still be named
        # without crashing the summary.
        no_cap = (
            "NIXL disk budget: 0 GiB = no cap; the persistent NIXL "
            "cache stays enabled and keeps growing"
        )
        parse = runtime_max_cache_gb_parser()
        nixl = pc.specs_for("native")["SGLANG_HICACHE_NIXL_MAX_CACHE_GB"]
        for spelling in ("0", "0.0", "0.00", ".0", "00", "0."):
            with self.subTest(spelling=spelling):
                self.assertEqual(pc.validate_value(nixl, spelling, "t"), spelling)
                self.assertEqual(parse(spelling, spelling), 0.0)
                plan = self.native_plan(
                    {**self.native_env(), "SGLANG_HICACHE_NIXL_MAX_CACHE_GB": spelling}
                )
                self.assertEqual(plan.errors, [])
                self.assertIn(no_cap, plan.summary)
        # A real cap is still reported as a cap, and junk never raises.
        plan = self.native_plan(
            {**self.native_env(), "SGLANG_HICACHE_NIXL_MAX_CACHE_GB": "0.5"}
        )
        self.assertIn(
            "NIXL disk budget: 0.5 GiB cap on the persistent NIXL "
            "cache dirs (the cache stays enabled)",
            plan.summary,
        )
        for junk in ("junk", "nan", "inf", "200 GiB"):
            with self.subTest(junk=junk):
                self.assertIn(" GiB cap", pc._nixl_budget_line(junk))

    def test_saved_blank_suppresses_the_inherited_environment(self):
        # John's confirmed case: MAX_RUNNING_REQUESTS='' saved + ambient 8.
        # The plan must export the blank (recipe ${VAR:-4} then yields 4),
        # not omit the key and let 8 leak through to the recipe.
        plan = self.native_plan(
            {**self.native_env(), "MAX_RUNNING_REQUESTS": ""},
            environ={"MAX_RUNNING_REQUESTS": "8"},
        )
        # No utility default -> export the blank so the recipe's ${VAR:-4}
        # fires; the file keeps the raw blank so the choice survives reloads.
        self.assertEqual(plan.env["MAX_RUNNING_REQUESTS"], "")
        self.assertEqual(plan.config.values["MAX_RUNNING_REQUESTS"], "")
        self.assertIn("blank", plan.origins["MAX_RUNNING_REQUESTS"])
        # A key never saved keeps the inherited value, exactly as before.
        plan = self.native_plan(
            self.native_env(), environ={"MAX_RUNNING_REQUESTS": "8"}
        )
        self.assertEqual(plan.env["MAX_RUNNING_REQUESTS"], "8")
        self.assertEqual(plan.origins["MAX_RUNNING_REQUESTS"], "inherited environment")
        # A blank nvme choice is treated as empty for validation too.
        plan = self.native_plan(
            {
                **self.native_env(),
                "PENNY_PLE_BACKEND": "nvme",
                "PENNY_PLE_NVME_MODEL": "",
            },
            environ={"PENNY_PLE_NVME_MODEL": str(self.dense_model)},
        )
        self.assertIn("PENNY_PLE_NVME_MODEL", self.messages(plan, "error"))

    def test_unset_capacity_keys_stay_unset_for_the_recipe(self):
        plan = self.native_plan(self.native_env())
        self.assertNotIn("MAX_RUNNING_REQUESTS", plan.env)
        self.assertNotIn("MAX_TOTAL_TOKENS", plan.env)
        self.assertEqual(plan.env["SGLANG_HICACHE_NIXL_MAX_CACHE_GB"], "0")

    def test_profile_switch_requires_the_draft(self):
        plan = self.native_plan(self.native_env(), profile="27b")
        self.assertTrue(any("DRAFT_MODEL" in issue.message for issue in plan.errors))
        plan = self.native_plan(
            self.native_env(
                TARGET_MODEL=str(self.dense_model), DRAFT_MODEL=str(self.draft_model)
            ),
            profile="27b",
        )
        self.assertEqual(plan.errors, [])
        self.assertEqual(plan.env["DRAFT_MODEL"], str(self.draft_model))

    def test_recipe_choice_follows_profile(self):
        for profile, recipe in pc.RECIPE_BY_PROFILE.items():
            dense = profile == "27b"
            plan = self.native_plan(
                self.native_env(
                    TARGET_MODEL=str(self.dense_model if dense else self.next_model),
                    DRAFT_MODEL=str(self.draft_model) if dense else None,
                ),
                profile=profile,
            )
            self.assertEqual(Path(plan.argv[0]).name, recipe)

    def test_next_model_on_27b_profile_is_a_clear_mixup_error(self):
        plan = self.native_plan(
            {
                "REPO_ROOT": str(self.repo),
                "VENV_PATH": str(self.venv),
                "TARGET_MODEL": str(self.next_model),
                "DRAFT_MODEL": str(self.draft_model),
                "CACHE_BASE": str(self.cache),
                "NIXL_STORAGE_BASE": str(self.nixl),
            },
            profile="27b",
        )
        self.assertIn("clear mixup", self.messages(plan, "error"))

    def test_27b_model_on_next_profile_is_a_clear_mixup_error(self):
        plan = self.native_plan(
            {**self.native_env(), "TARGET_MODEL": str(self.dense_model)}
        )
        self.assertIn("clear mixup", self.messages(plan, "error"))

    def test_next_plain_shares_the_next_family(self):
        plan = self.native_plan(
            {**self.native_env(), "TARGET_MODEL": str(self.next_model)},
            profile="next-plain",
        )
        self.assertEqual(plan.errors, [])
        self.assertEqual(self.messages(plan, "warn"), "")

    def test_draft_checkpoint_metadata_is_checked_too(self):
        # A dense draft on 27b is fine; a Next draft is a clear mixup error.
        plan = self.native_plan(
            {
                **self.native_env(),
                "TARGET_MODEL": str(self.dense_model),
                "DRAFT_MODEL": str(self.draft_model),
            },
            profile="27b",
        )
        self.assertEqual(plan.errors, [])
        plan = self.native_plan(
            {
                **self.native_env(),
                "TARGET_MODEL": str(self.dense_model),
                "DRAFT_MODEL": str(self.next_model),
            },
            profile="27b",
        )
        self.assertIn("clear mixup", self.messages(plan, "error"))

    def test_unknown_architecture_and_missing_config_are_not_rejected(self):
        plan = self.native_plan(
            {**self.native_env(), "TARGET_MODEL": str(self.custom_model)}
        )
        self.assertEqual(plan.errors, [])
        self.assertEqual(self.messages(plan, "warn"), "")
        odd = self.models / "custom quant no config"
        odd.mkdir()
        plan = self.native_plan({**self.native_env(), "TARGET_MODEL": str(odd)})
        self.assertEqual(plan.errors, [])
        self.assertIn("config.json is missing", self.messages(plan, "warn"))

    def test_missing_writable_roots_report_the_exact_mkdir_command(self):
        plan = self.native_plan(
            {
                **self.native_env(),
                "CACHE_BASE": str(self.cache / "not-yet" / "deep"),
                "NIXL_STORAGE_BASE": str(self.nixl),
            }
        )
        self.assertEqual(plan.errors, [])
        self.assertIn(
            f"mkdir -p {str(self.cache / 'not-yet' / 'deep')}",
            self.messages(plan, "warn"),
        )

    def test_roots_that_are_files_or_missing_volume_are_errors(self):
        blocker = self.base / "blocker"
        blocker.write_text("x")
        plan = self.native_plan(
            {**self.native_env(), "NIXL_STORAGE_BASE": str(blocker)}
        )
        self.assertIn("not-a-directory", self.messages(plan, "error"))

    def test_nvme_backend_requires_the_prepared_snapshot(self):
        plan = self.native_plan({**self.native_env(), "PENNY_PLE_BACKEND": "nvme"})
        self.assertIn("PENNY_PLE_NVME_MODEL", self.messages(plan, "error"))
        plan = self.native_plan(
            {
                **self.native_env(),
                "PENNY_PLE_BACKEND": "nvme",
                "PENNY_PLE_NVME_MODEL": str(self.next_model),
            }
        )
        self.assertEqual(plan.errors, [])

    def test_missing_runtime_reports_the_origin_of_the_path(self):
        plan = self.native_plan(
            {**self.native_env(), "VENV_PATH": str(self.base / "gone")}
        )
        self.assertIn("saved file", self.messages(plan, "error"))

    def test_invalid_saved_values_fail_before_launch(self):
        self.write_native_config({**self.native_env(), "MAX_RUNNING_REQUESTS": "0"})
        with self.assertRaises(pc.ConfigError):
            pc.load_config("native", self.config_path, {}, self.repo)

    def test_gpu_index_alone_is_allowed_but_garbage_is_not(self):
        self.assertEqual(
            pc.validate_value(pc.specs_for("native")["GPU"], "1", "t"), "1"
        )
        self.assertEqual(
            pc.validate_value(pc.specs_for("native")["GPU"], "GPU-abcdef", "t"),
            "GPU-abcdef",
        )
        # The list form is what a multi-rank launch names (CUDA_VISIBLE_DEVICES
        # and `--gpus device=…` both take exactly this), and the order is kept.
        for good in ("0,1", "1,0", "GPU-abcdef,GPU-12345", "0,GPU-abcdef"):
            self.assertEqual(
                pc.validate_value(pc.specs_for("native")["GPU"], good, "t"), good
            )
        for bad in ("0 1", "card 0", "0,", "0,,1", "0, 1"):
            with self.assertRaises(pc.ConfigError):
                pc.validate_value(pc.specs_for("native")["GPU"], bad, "t")
        self.assertEqual(
            pc.validate_value(pc.specs_for("container")["NVIDIA_GPU"], "0,1", "t"),
            "0,1",
        )

    # --- the two-GPU preflight: TP ranks, devices, and packed scales -------

    def test_tp2_on_one_configured_device_is_refused_before_the_recipe(self):
        # The recipe refuses this with torch's device count at launch; the plan
        # check says it from the settings, so --check stays GPU-free and a
        # real one-device choice is never called ready for two ranks.
        errors = self.native_plan(self.native_env(GPU="0", TP_SIZE="2")).errors
        self.assertEqual([issue.key for issue in errors], ["GPU"])
        self.assertIn("TP_SIZE=2 needs 2 distinct GPU device(s)", errors[0].message)
        self.assertIn("GPU=0 names 1", errors[0].message)
        self.assertIn("for example 0,1", errors[0].message)
        self.assertIn("CUDA_VISIBLE_DEVICES", errors[0].message)
        # A deterministic refusal is not a 'save anyway' candidate.
        self.assertFalse(errors[0].overridable)

    def test_an_ordered_device_pair_is_the_valid_tp2_route(self):
        # Both cards named, in the operator's own order, and nothing else moves.
        plan = self.native_plan(self.native_env(GPU="1,0", TP_SIZE="2"))
        self.assertEqual(plan.errors, [])
        self.assertEqual(plan.env["CUDA_VISIBLE_DEVICES"], "1,0")
        self.assertIn("GPU: 1,0", "\n".join(plan.summary))
        self.assertEqual(
            plan.argv,
            [str(self.repo / "configs/pennyroyal/serve-flash-next-frspec.sh")],
        )

    def test_a_repeated_device_is_refused_however_it_is_spelled(self):
        # Canonicalising is textual, not numeric, and no duplicate is quietly
        # deduplicated while the original list is still launched: torch's
        # visibility parser refuses a list with a repeated id outright, so
        # `0,1,1` is refused even where two distinct ids would satisfy TP2.
        self.assertEqual(pc.device_selection("0,00,7"), (["0", "0", "7"], []))
        self.assertEqual(pc.device_selection("0" * 40 + "1,1"), (["1", "1"], []))
        errors = self.native_plan(self.native_env(GPU="0,00")).errors
        self.assertIn("GPU=0,00 names 0 twice", errors[0].message)
        errors = self.native_plan(self.native_env(GPU="0,1,1", TP_SIZE="2")).errors
        self.assertIn("names 1 twice", errors[0].message)
        self.assertNotIn("needs 2 distinct GPU device(s)", errors[0].message)
        self.assertEqual([issue.key for issue in errors], ["GPU"])
        self.assertFalse(errors[0].overridable)

    def test_a_native_mixed_index_and_uuid_list_proves_no_devices(self):
        # The CUDA visibility parser truncates a mixed list to the leading
        # indices, so it cannot show a two-rank launch its ranks; a list of one
        # kind, and the single forms, keep working.
        errors = self.native_plan(
            self.native_env(GPU="0,GPU-abcdef", TP_SIZE="2")
        ).errors
        self.assertIn("mixes indices with UUIDs", errors[0].message)
        self.assertNotIn("needs 2 distinct GPU device(s)", errors[0].message)
        self.assertEqual(
            self.native_plan(
                self.native_env(TP_SIZE="2"),
                environ={"CUDA_VISIBLE_DEVICES": "GPU-abcdef,GPU-12345"},
            ).errors,
            [],
        )
        self.assertEqual(self.native_plan(self.native_env(GPU="GPU-abcdef")).errors, [])

    def test_an_inherited_device_list_is_parsed_by_the_same_rules(self):
        # An ambient CUDA_VISIBLE_DEVICES never passed through the saved-file
        # validator, so junk members are refused here rather than counted -- and
        # no hardware lookup is involved either way.
        def inherited(value: str, tp: str = "2") -> str:
            return self.messages(
                self.native_plan(
                    self.native_env(TP_SIZE=tp, GPU=None),
                    environ={"CUDA_VISIBLE_DEVICES": value},
                ),
                "error",
            )

        self.assertIn("names '' where a device belongs", inherited("0,,1"))
        self.assertIn("names 'banana'", inherited("0,banana"))
        self.assertIn("names ' 1'", inherited("0, 1"))
        # The malformed member is reported at TP1 too, where the count alone
        # would have hidden it, and a saved one fails at load instead.
        self.assertIn("names 'banana'", inherited("0,banana", tp=""))
        with self.assertRaises(pc.ConfigError):
            self.native_plan(self.native_env(GPU="0,banana", TP_SIZE="2"))

    def test_a_saved_blank_legacy_device_key_asks_for_the_recipe_range(self):
        # CUDA_VISIBLE_DEVICES saved blank is the forwarded legacy key, not zero
        # devices: the maintained recipe derives its own 0..TP_SIZE-1 list (and
        # the 27b recipe's pinned TP1 resolves to device 0), which is exactly as
        # wide as the ranks -- so only a dedicated preprocessor outgrows it.
        blank = {**self.native_env(TP_SIZE="2"), "CUDA_VISIBLE_DEVICES": ""}
        plan = self.native_plan(blank)
        self.assertEqual(plan.errors, [])
        self.assertEqual(plan.env["CUDA_VISIBLE_DEVICES"], "")
        sidecar = self.native_plan(
            {
                **self.native_env(TP_SIZE="2", SGLANG_MM_PREPROCESS_DEVICE="cuda:2"),
                "CUDA_VISIBLE_DEVICES": "",
            }
        )
        self.assertIn(
            "leaves the devices to the recipe", self.messages(sidecar, "error")
        )
        self.assertIn("needs 3", self.messages(sidecar, "error"))
        legacy_27b = self.native_plan(
            {
                **self.native_env(
                    TARGET_MODEL=str(self.dense_model),
                    DRAFT_MODEL=str(self.draft_model),
                    CUDA_VISIBLE_DEVICES="",
                )
            },
            profile="27b",
        )
        self.assertEqual(legacy_27b.errors, [])

    def test_the_preprocessing_sidecar_stays_the_extra_device_it_always_was(self):
        # The recipe's own sizing: the model ranks take the logical devices
        # 0..TP-1, and a preprocessor named outside that range is one device
        # more rather than one of the ranks.
        def messages(devices: str, tp: str, preprocess: str) -> str:
            return self.messages(
                self.native_plan(
                    self.native_env(
                        GPU=devices, TP_SIZE=tp, SGLANG_MM_PREPROCESS_DEVICE=preprocess
                    )
                ),
                "error",
            )

        self.assertIn(
            "needs 3 distinct GPU device(s) + the cuda:2 preprocessor",
            messages("0,1", "2", "cuda:2"),
        )
        self.assertEqual(messages("0,1,2", "2", "cuda:2"), "")
        self.assertEqual(messages("0,1", "2", "cuda:1"), "")
        self.assertEqual(messages("0,1", "2", "cpu"), "")
        self.assertEqual(messages("0", "", "cpu"), "")
        # The bounded example stays bounded however many ranks are requested.
        self.assertIn("for example 0,1,2", messages("0", "4", "cpu"))

    def test_packed_scales_on_one_device_stay_the_qualified_tp1_launch(self):
        plan = self.native_plan(
            self.native_env(GPU="0", PENNY_MOE_RUNNER_BACKEND=pc.PACKED_MOE_RUNNER)
        )
        self.assertEqual(plan.errors, [])
        self.assertEqual(plan.env["PENNY_MOE_RUNNER_BACKEND"], pc.PACKED_MOE_RUNNER)

    def test_packed_scales_at_tp2_are_refused_and_say_what_tp2_selects(self):
        # Two devices are named here, so this failure is independent of the
        # device count above: only the packed-scales rule can fire. The wording
        # keeps the TP2 default (the model's default scales) apart from the
        # optional CUTLASS control, and says where the stale request came from.
        errors = self.native_plan(
            self.native_env(
                GPU="0,1", TP_SIZE="2", PENNY_MOE_RUNNER_BACKEND=pc.PACKED_MOE_RUNNER
            )
        ).errors
        self.assertEqual([issue.key for issue in errors], ["TP_SIZE"])
        self.assertFalse(errors[0].overridable)
        message = errors[0].message
        self.assertIn("packed scales are single-rank", message)
        self.assertIn("default scales (flashinfer_sm12x_nvfp4)", message)
        self.assertIn("flashinfer_cutlass is the optional CUTLASS control", message)
        self.assertIn("it is saved in", message)
        self.assertIn("delete or blank that line", message)
        self.assertNotIn("distinct GPU device(s)", message)
        # At TP2 the default scales, the CUTLASS control and an unset selector
        # are all launches this preflight leaves alone.
        for runner in ("flashinfer_sm12x_nvfp4", "flashinfer_cutlass", ""):
            self.assertEqual(
                self.native_plan(
                    self.native_env(
                        GPU="0,1", TP_SIZE="2", PENNY_MOE_RUNNER_BACKEND=runner
                    )
                ).errors,
                [],
                runner,
            )

    def test_the_packed_refusal_reads_the_value_the_launch_will_see(self):
        # An ambient export is this launch's value while the key stays unsaved,
        # and a saved blank is the explicit "the recipe decides" answer that
        # suppresses it -- the precedence every other setting has.
        ambient = self.native_plan(
            self.native_env(GPU="0,1", TP_SIZE="2"),
            environ={"PENNY_MOE_RUNNER_BACKEND": pc.PACKED_MOE_RUNNER},
        )
        messages = self.messages(ambient, "error")
        self.assertIn("packed scales are single-rank", messages)
        self.assertIn("it is inherited from your shell", messages)
        suppressed = self.native_plan(
            {
                **self.native_env(GPU="0,1", TP_SIZE="2"),
                "PENNY_MOE_RUNNER_BACKEND": "",
            },
            environ={"PENNY_MOE_RUNNER_BACKEND": pc.PACKED_MOE_RUNNER},
        )
        self.assertEqual(suppressed.errors, [])
        self.assertEqual(suppressed.env["PENNY_MOE_RUNNER_BACKEND"], "")

    def test_the_plain_nextn_recipe_is_never_asked_to_pack(self):
        # serve-flash-next.sh runs the CUTLASS runner at any topology and refuses
        # the packed name; the FR-Spec profile beside it keeps packed TP1. The
        # next-plain wording recommends no SM12x override, because that recipe
        # has no SM12x runner to name.
        messages = self.messages(
            self.native_plan(
                self.native_env(PENNY_MOE_RUNNER_BACKEND=pc.PACKED_MOE_RUNNER),
                profile="next-plain",
            ),
            "error",
        )
        self.assertIn("runs the CUTLASS runner", messages)
        self.assertIn("no SM12x target to pack at any TP_SIZE", messages)
        self.assertIn("choose the next profile", messages)
        self.assertNotIn("flashinfer_sm12x_nvfp4) here", messages)
        # The DFlash2 recipe names no target runner at all, so it is outside
        # this rule: an unrelated saved selector is forwarded, not refused.
        self.assertEqual(
            self.native_plan(
                self.native_env(
                    GPU="0,1",
                    TP_SIZE="2",
                    DRAFT_MODEL=str(self.custom_model),
                    PENNY_MOE_RUNNER_BACKEND=pc.PACKED_MOE_RUNNER,
                ),
                profile="next-dflash2",
            ).errors,
            [],
        )

    def test_the_packed_refusal_matches_the_recipe_selector(self):
        # One drift guard against the rule itself: the shipped helper is what
        # both FR-Spec entry points run, so ask it about the two topologies this
        # check predicts and require the same answer. The rest of the selector
        # matrix belongs to test_penny_recipes.py.
        helper = ROOT / "configs" / "pennyroyal" / "qfn-execution.sh"

        def recipe_refuses(tp: str) -> bool:
            run = subprocess.run(
                [
                    "bash",
                    "-c",
                    f'set -euo pipefail; source "{helper}"; '
                    f"pennyroyal_frspec_moe_runner {tp} frspec",
                ],
                capture_output=True,
                text=True,
                check=False,
                env={
                    "PATH": os.environ["PATH"],
                    "PENNY_MOE_RUNNER_BACKEND": pc.PACKED_MOE_RUNNER,
                },
            )
            return run.returncode != 0

        for tp in ("1", "2"):
            errors = self.native_plan(
                self.native_env(
                    GPU="0,1", TP_SIZE=tp, PENNY_MOE_RUNNER_BACKEND=pc.PACKED_MOE_RUNNER
                )
            ).errors
            refused = any("packed scales" in issue.message for issue in errors)
            self.assertEqual(refused, recipe_refuses(tp), f"TP_SIZE={tp}")

    def test_the_27b_pinned_tp1_is_not_counted_against_the_device_list(self):
        # That recipe's launch line pins TP1, so the saved TP2 is refused as a
        # knob the profile does not have -- not as a missing second card.
        messages = self.messages(
            self.native_plan(
                self.native_env(
                    TARGET_MODEL=str(self.dense_model),
                    DRAFT_MODEL=str(self.draft_model),
                    GPU="0",
                    TP_SIZE="2",
                ),
                profile="27b",
            ),
            "error",
        )
        self.assertIn("is not a setting of the 27b profile", messages)
        self.assertNotIn("distinct GPU device(s)", messages)

    def test_unknown_keys_are_preserved_and_exported(self):
        values = dict(self.native_env())
        values["MY_ADVANCED"] = "keep $this"
        plan = self.native_plan(values)
        self.assertEqual(plan.env["MY_ADVANCED"], "keep $this")
        self.assertEqual(plan.config.unknown, {"MY_ADVANCED": "keep $this"})

    # --- WSL2 host-memory workaround (SGLANG_HICACHE_TORCH_PINNED_ALLOC) -----

    def wsl2_spec(self):
        spec = pc.specs_for("native")["SGLANG_HICACHE_TORCH_PINNED_ALLOC"]
        self.assertEqual(spec.kind, "bool")
        self.assertEqual(spec.default, "false")
        self.assertTrue(spec.advanced)
        return spec

    def test_wsl2_flag_is_saved_normalized_and_exported_to_the_recipe(self):
        self.wsl2_spec()
        for answer, wanted in (
            ("yes", "true"),
            ("1", "true"),
            ("on", "true"),
            ("no", "false"),
            ("0", "false"),
            ("off", "false"),
            ("true", "true"),
            ("FALSE", "false"),
        ):
            plan = self.native_plan(
                {**self.native_env(), "SGLANG_HICACHE_TORCH_PINNED_ALLOC": answer}
            )
            self.assertEqual(plan.env["SGLANG_HICACHE_TORCH_PINNED_ALLOC"], wanted)
            self.assertIn(
                f"SGLANG_HICACHE_TORCH_PINNED_ALLOC={wanted}", pc.launch_display(plan)
            )

    def test_unset_wsl2_flag_off_by_default_and_inherits_only_when_unsaved(self):
        plan = self.native_plan(self.native_env())
        self.assertEqual(plan.env["SGLANG_HICACHE_TORCH_PINNED_ALLOC"], "false")
        plan = self.native_plan(
            self.native_env(), environ={"SGLANG_HICACHE_TORCH_PINNED_ALLOC": "true"}
        )
        self.assertEqual(plan.env["SGLANG_HICACHE_TORCH_PINNED_ALLOC"], "true")

    def test_explicit_false_wsl2_flag_beats_an_inherited_true_natively(self):
        plan = self.native_plan(
            {**self.native_env(), "SGLANG_HICACHE_TORCH_PINNED_ALLOC": "false"},
            environ={"SGLANG_HICACHE_TORCH_PINNED_ALLOC": "true"},
        )
        self.assertEqual(plan.env["SGLANG_HICACHE_TORCH_PINNED_ALLOC"], "false")
        self.assertEqual(
            plan.origins["SGLANG_HICACHE_TORCH_PINNED_ALLOC"], "saved file"
        )

    def test_invalid_wsl2_flag_fails_clearly(self):
        spec = self.wsl2_spec()
        for bad in ("maybe", "2", "true false", "yes please"):
            with self.assertRaises(pc.ConfigError) as caught:
                pc.validate_value(spec, bad, "test")
            self.assertIn(
                "SGLANG_HICACHE_TORCH_PINNED_ALLOC must be true or "
                f"false, got {bad!r}",
                str(caught.exception),
            )
        self.write_native_config(
            {**self.native_env(), "SGLANG_HICACHE_TORCH_PINNED_ALLOC": "maybe"}
        )
        run = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "penny_config.py"),
                "--mode",
                "native",
                "--config",
                str(self.config_path),
                "--check",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(run.returncode, 2)
        self.assertIn(
            "SGLANG_HICACHE_TORCH_PINNED_ALLOC must be true or false", run.stderr
        )

    def test_check_and_show_config_exercise_the_real_cli(self):
        self.write_native_config(self.native_env())
        run = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "penny_config.py"),
                "--mode",
                "native",
                "--config",
                str(self.config_path),
                "--show-config",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("launch command:", run.stdout)
        # --check never imports the model stack.
        run = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; sys.path.insert(0, %r); import penny_config as pc; "
                "rc = pc.main(['--mode','native','--config',%r,'--check']); "
                "print('TORCH_LOADED' if 'torch' in sys.modules else 'NO_TORCH', rc)"
                % (str(SCRIPTS), str(self.config_path)),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("NO_TORCH 0", run.stdout)

    def test_bad_value_exits_nonzero_with_a_readable_reason(self):
        self.config_path.write_text("MAX_RUNNING_REQUESTS=zero\n")
        run = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "penny_config.py"),
                "--mode",
                "native",
                "--config",
                str(self.config_path),
                "--check",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(run.returncode, 2)
        self.assertIn("positive integer", run.stderr)


class MTPPolicySelectionTests(FixtureMixin):
    """One setting, three policies, and the precedence an operator can rely on."""

    def test_the_choice_round_trips_and_names_the_launch(self):
        # Saved, reloaded, and printed: the preview has to say which policy runs,
        # from which bundled file, at which launch width.
        for name, (asset, steps, draft_tokens) in pc.MTP_POLICY_SPEC.items():
            with self.subTest(policy=name):
                plan = self.native_plan({**self.native_env(), "PENNY_MTP_POLICY": name})
                self.assertEqual(plan.errors, [])
                self.assertEqual(plan.env["PENNY_MTP_POLICY"], name)
                self.assertEqual(plan.origins["PENNY_MTP_POLICY"], "saved file")
                line = [line for line in plan.summary if "MTP width policy" in line][0]
                self.assertIn(f"MTP width policy: {name}", line)
                self.assertIn(f"{pc.RECIPE_DIR_RELPATH}/{asset}", line)
                self.assertIn(f"--speculative-num-steps {steps}", line)
                self.assertIn(f"--speculative-num-draft-tokens {draft_tokens}", line)
                # The saved bytes reload to the same plan, and the printed launch
                # command carries the choice.
                reloaded = pc.read_env_file(plan.config.path)
                self.assertEqual(reloaded["PENNY_MTP_POLICY"], name)
                self.assertIn(f"PENNY_MTP_POLICY={name}", pc.launch_display(plan))

    def test_choosing_nothing_leaves_the_recipe_default_alone(self):
        # Nothing saved and nothing exported: no policy is invented for the launch
        # (the recipe answers, so an older image keeps the policy it was qualified
        # with), and the summary reports that answer for the ranks named. The
        # qualified single-GPU FR-Spec launch -- TP_SIZE omitted, blank or 1 --
        # routes fixed-w4 with its 7/36 capacity pair; TP2 up and next-plain stay
        # tiered with 4/24, so no new default reaches a topology that did not
        # qualify on it.
        for values, profile, expected in (
            ({}, "next", "fixed-w4"),
            ({"TP_SIZE": ""}, "next", "fixed-w4"),
            ({"TP_SIZE": "1"}, "next", "fixed-w4"),
            ({"TP_SIZE": "2", "GPU": "0,1"}, "next", "tiered"),
            ({}, "next-plain", "tiered"),
            ({"TP_SIZE": "1"}, "next-plain", "tiered"),
            ({"TP_SIZE": "2", "GPU": "0,1"}, "next-plain", "tiered"),
        ):
            with self.subTest(profile=profile, **values):
                plan = self.native_plan(
                    {**self.native_env(), **values}, profile=profile
                )
                self.assertEqual(plan.errors, [])
                self.assertNotIn("PENNY_MTP_POLICY", plan.env)
                self.assertEqual(plan.origins["PENNY_MTP_POLICY"], "not set")
                self.assertNotIn("MAX_RUNNING_REQUESTS", plan.env)
                self.assertNotIn("MAX_MAMBA_CACHE_SIZE", plan.env)
                line = [line for line in plan.summary if "MTP width policy" in line][0]
                self.assertIn("MTP width policy: recipe default", line)
                self.assertIn(expected, line)
                # An implicit answer is not this utility's to resolve, so the line
                # carries no capacity pair, no policy file and no launch flag.
                self.assertNotIn("--speculative", line)
                self.assertNotIn("requests", line)

    def test_the_saved_policy_wins_over_the_environment_like_any_setting(self):
        # This key has no precedence of its own. A saved adaptive setup is not
        # defeated by an inherited fixed-w4, the same way a saved PLE backend or
        # capacity number is not, and the preview says where the value came from.
        plan = self.native_plan(
            {**self.native_env(), "PENNY_MTP_POLICY": "adaptive"},
            environ={"PENNY_MTP_POLICY": "fixed-w4"},
        )
        self.assertEqual(plan.env["PENNY_MTP_POLICY"], "adaptive")
        self.assertEqual(plan.origins["PENNY_MTP_POLICY"], "saved file")
        self.assertIn("MTP width policy: adaptive", "\n".join(plan.summary))
        # The one-command form is honoured where the shell is the only place a
        # value was ever given: nothing saved, so the inherited choice launches.
        plan = self.native_plan(
            self.native_env(), environ={"PENNY_MTP_POLICY": "fixed-w4"}
        )
        self.assertEqual(plan.env["PENNY_MTP_POLICY"], "fixed-w4")
        self.assertEqual(plan.origins["PENNY_MTP_POLICY"], "inherited environment")
        line = [line for line in plan.summary if "MTP width policy" in line][0]
        self.assertIn("MTP width policy: fixed-w4", line)
        self.assertIn("(from inherited environment)", line)
        # A saved blank is a decision, not an absence: it suppresses the shell
        # value and asks the recipe, so the topology default launches. The
        # inherited answer is adaptive, which is the default at neither topology,
        # so a shell value leaking through could not be mistaken for this.
        for values, expected in (
            ({}, "fixed-w4"),
            ({"TP_SIZE": "2", "GPU": "0,1"}, "tiered"),
        ):
            with self.subTest(values=values):
                plan = self.native_plan(
                    {**self.native_env(), "PENNY_MTP_POLICY": "", **values},
                    environ={"PENNY_MTP_POLICY": "adaptive"},
                )
                self.assertEqual(plan.env["PENNY_MTP_POLICY"], "")
                self.assertIn("blank", plan.origins["PENNY_MTP_POLICY"])
                line = [line for line in plan.summary if "MTP width policy" in line][0]
                self.assertIn("MTP width policy: recipe default", line)
                self.assertIn(expected, line)
                self.assertIn("saved blank", line)
        # Nothing here moved another key's precedence.
        plan = self.native_plan(
            {**self.native_env(), "MAX_RUNNING_REQUESTS": "4"},
            environ={"MAX_RUNNING_REQUESTS": "8", "PENNY_MTP_POLICY": "adaptive"},
        )
        self.assertEqual(plan.env["MAX_RUNNING_REQUESTS"], "4")
        self.assertEqual(plan.env["PENNY_MTP_POLICY"], "adaptive")

    def test_an_invalid_policy_is_refused_from_file_and_environment(self):
        # A saved value goes through the shared enum validator, so a typo fails
        # the preview and --check rather than reaching a launch line.
        for environ in ({}, {"PENNY_MTP_POLICY": "w6"}):
            with self.subTest(environ=environ):
                self.write_native_config(
                    {**self.native_env(), "PENNY_MTP_POLICY": "w6"}
                )
                with self.assertRaises(pc.ConfigError) as caught:
                    pc.load_config("native", self.config_path, environ, self.repo)
                self.assertIn(
                    "PENNY_MTP_POLICY must be one of tiered, adaptive, fixed-w4",
                    str(caught.exception),
                )
        # An inherited value is adopted without extra checks, as every other
        # inherited value is (PENNY_PLE_BACKEND=banana gets through too), and the
        # shared selector refuses it at launch instead: see the recipe test and
        # the container launch test, both of which launch PENNY_MTP_POLICY=w6.
        self.write_native_config(self.native_env())
        config = pc.load_config("native", self.config_path, {}, self.repo)
        plan = pc.build_plan(
            "native", config, {"PENNY_MTP_POLICY": "wide"}, repo_root=self.repo
        )
        self.assertEqual(plan.env["PENNY_MTP_POLICY"], "wide")
        self.assertEqual(plan.origins["PENNY_MTP_POLICY"], "inherited environment")

    def test_the_other_profiles_keep_their_own_routing(self):
        # The DFlash2 recipes route their widths from their own policy file, so
        # this selector is not a setting either one reads. Saved, exported or
        # neither, they launch what they always launched and their summary says
        # what it always said: hiding the knob from setup must not turn a saved
        # native value into a reason a profile switch fails.
        for profile in ("next-dflash2", "27b"):
            for saved in ("fixed-w4", "adaptive", ""):
                for environ in ({}, {"PENNY_MTP_POLICY": "adaptive"}):
                    with self.subTest(profile=profile, saved=saved, environ=environ):
                        plan = self.native_plan(
                            {
                                **self.native_env(),
                                "TARGET_MODEL": str(self.dense_model),
                                "DRAFT_MODEL": str(self.draft_model),
                                "PENNY_MTP_POLICY": saved,
                            },
                            profile=profile,
                            environ=environ,
                        )
                        self.assertNotIn(
                            "PENNY_MTP_POLICY", self.messages(plan, "error")
                        )
                        self.assertEqual(
                            [
                                line
                                for line in plan.summary
                                if "MTP width policy" in line
                            ],
                            [],
                        )
                        self.assertIn(
                            pc.RECIPE_BY_PROFILE[profile], Path(plan.argv[0]).name
                        )
                        # The recipe line is a single path: no policy flag rides
                        # along, and the profile's own policy file is unchanged.
                        self.assertNotIn("--speculative-adaptive", plan.argv)

    def test_compose_forwards_the_policy_the_launcher_and_recipe_agree_on(self):
        compose = (ROOT / pc.COMPOSE_RELPATH).read_text()
        self.assertIn("PENNY_MTP_POLICY: ${PENNY_MTP_POLICY:-}", compose)
        env_example = (ROOT / "docker/pennyroyal/.env.example").read_text()
        self.assertIn("#PENNY_MTP_POLICY=tiered", env_example)
        self.assertIn(
            "#PENNY_MTP_POLICY=tiered",
            (ROOT / "configs" / "pennyroyal" / "pennyroyal.env.example").read_text(),
        )
        # The image entrypoint treats Compose's empty passthrough as unset.
        self.assertIn(
            "PENNY_MTP_POLICY",
            (ROOT / "docker/pennyroyal/entrypoint.sh").read_text(),
        )


class LauncherTests(FixtureMixin):
    def test_run_penny_delegates_saved_environment_to_a_fake_recipe(self):
        capture = self.base / "capture"
        stub = self.repo / "configs/pennyroyal/serve-flash-next-frspec.sh"
        stub.write_text(
            "#!/usr/bin/env bash\n"
            'printf \'argv=%s\\0\' "$0" > "$CAPTURE"\n'
            "for n in REPO_ROOT SGLANG_EXE PYTHON TARGET_MODEL "
            "CACHE_BASE NIXL_STORAGE_BASE CUDA_VISIBLE_DEVICES "
            "SGLANG_HICACHE_NIXL_MAX_CACHE_GB "
            "SGLANG_HICACHE_TORCH_PINNED_ALLOC MY_KEY; do "
            'printf "%s=%s\\0" "$n" "${!n-}" >> "$CAPTURE"; done\n'
        )
        stub.chmod(0o755)
        self.write_native_config(
            {
                **self.native_env(),
                "GPU": "1",
                "SGLANG_HICACHE_TORCH_PINNED_ALLOC": "yes",
                "MY_KEY": "value with spaces $literal",
            }
        )
        env = dict(os.environ, CAPTURE=str(capture))
        run = subprocess.run(
            [str(ROOT / "run-penny"), "--config", str(self.config_path)],
            capture_output=True,
            text=True,
            check=False,
            env=env,
            cwd=str(ROOT),
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        entries = [item.decode() for item in capture.read_bytes().split(b"\0") if item]
        self.assertEqual(
            entries[0].split("=", 1)[1],
            str(self.repo / "configs/pennyroyal/" "serve-flash-next-frspec.sh"),
        )
        fields = dict(entry.split("=", 1) for entry in entries[1:])
        self.assertEqual(fields["TARGET_MODEL"], str(self.next_model))
        self.assertEqual(fields["CUDA_VISIBLE_DEVICES"], "1")
        self.assertEqual(fields["MY_KEY"], "value with spaces $literal")
        self.assertEqual(fields["SGLANG_HICACHE_NIXL_MAX_CACHE_GB"], "0")
        # The WSL2 workaround is normalized on save and reaches the recipe.
        self.assertEqual(fields["SGLANG_HICACHE_TORCH_PINNED_ALLOC"], "true")
        self.assertIn("Pennyroyal configuration", run.stderr)

    def test_run_penny_blank_saved_key_reaches_recipe_as_empty(self):
        # The executed environment must carry KEY='' (suppressing an exported
        # ambient 8), letting the recipe's own ${KEY:-4} pick 4 — while an
        # unsaved key still passes the ambient value through unchanged.
        capture = self.base / "capture"
        stub = self.repo / "configs/pennyroyal/serve-flash-next-frspec.sh"
        stub.write_text(
            "#!/usr/bin/env bash\n"
            'printf "raw=${MAX_RUNNING_REQUESTS-<unset>} '
            "effective=${MAX_RUNNING_REQUESTS:-4} "
            'second=${MAX_TOTAL_TOKENS-<unset>}\n" > "$CAPTURE"\n'
        )
        stub.chmod(0o755)
        self.write_native_config({**self.native_env(), "MAX_RUNNING_REQUESTS": ""})
        env = dict(
            os.environ,
            CAPTURE=str(capture),
            MAX_RUNNING_REQUESTS="8",
            MAX_TOTAL_TOKENS="99",
        )
        run = subprocess.run(
            [str(ROOT / "run-penny"), "--config", str(self.config_path)],
            capture_output=True,
            text=True,
            check=False,
            env=env,
            cwd=str(ROOT),
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        captured = capture.read_text().strip()
        self.assertIn("raw= effective=4", captured)  # blank exported -> default
        self.assertIn("second=99", captured)  # unsaved -> inherited
        # Without the saved blank line, the ambient value must still reach it.
        self.write_native_config(self.native_env())
        run = subprocess.run(
            [str(ROOT / "run-penny"), "--config", str(self.config_path)],
            capture_output=True,
            text=True,
            check=False,
            env=env,
            cwd=str(ROOT),
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("raw=8 effective=8", capture.read_text())

    def test_a_saved_token_cap_survives_the_reload_and_a_blank_means_automatic(self):
        # MAX_TOTAL_TOKENS is now purely the operator's own cap: a saved value
        # reaches the recipe verbatim, and a saved blank suppresses an ambient
        # one so the Flash-Next launcher sizes the KV pool from the memory it
        # profiles instead of reviving the removed 824,384 recipe preset.
        capture = self.base / "cap capture"
        stub = self.repo / "configs/pennyroyal/serve-flash-next-frspec.sh"
        stub.write_text(
            "#!/usr/bin/env bash\n"
            'printf "cap=${MAX_TOTAL_TOKENS-<unset>}\\n" > "$CAPTURE"\n'
        )
        stub.chmod(0o755)
        env = dict(os.environ, CAPTURE=str(capture), MAX_TOTAL_TOKENS="1048576")
        for saved, expected in (("1000000", "cap=1000000"), ("", "cap=")):
            with self.subTest(saved=saved):
                self.write_native_config(
                    {**self.native_env(), "MAX_TOTAL_TOKENS": saved}
                )
                run = subprocess.run(
                    [str(ROOT / "run-penny"), "--config", str(self.config_path)],
                    capture_output=True,
                    text=True,
                    check=False,
                    env=env,
                    cwd=str(ROOT),
                )
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(capture.read_text().strip(), expected)

    def test_run_penny_show_config_never_executes_the_recipe(self):
        capture = self.base / "never"
        stub = self.repo / "configs/pennyroyal/serve-flash-next-frspec.sh"
        stub.write_text(f'#!/usr/bin/env bash\nprintf ran > "{capture}"\n')
        stub.chmod(0o755)
        self.write_native_config(self.native_env())
        run = subprocess.run(
            [
                str(ROOT / "run-penny"),
                "--config",
                str(self.config_path),
                "--show-config",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("launch command:", run.stdout)
        self.assertFalse(capture.exists())

    def test_run_penny_check_stops_before_launch(self):
        # No saved file and no .venv in the checkout: validation must fail
        # without executing anything.
        run = subprocess.run(
            [str(ROOT / "run-penny"), "--config", str(self.config_path), "--check"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(run.returncode, 1)
        self.assertIn("TARGET_MODEL", run.stderr)
        run = subprocess.run(
            [str(ROOT / "run-penny"), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(run.returncode, 0)
        self.assertIn("--show-config", run.stdout)
        self.assertIn("--mode {native,container}", run.stdout)


class ContainerPlanTests(FixtureMixin):
    def setUp(self) -> None:
        FixtureMixin.setUp(self)  # shared with the generation checks below
        self.compose_dir = self.repo / "docker" / "pennyroyal"
        self.compose_dir.mkdir(parents=True)
        # The beta configurator generates the launch files from the shipped
        # examples, so the fixture repo carries them (by reference).
        (self.compose_dir / "launch").symlink_to(
            ROOT / "docker" / "pennyroyal" / "launch"
        )
        # Use the real repository Compose file so `config` renders the same
        # interpolation the deployment relies on.
        (self.compose_dir / "compose.yaml").write_text(
            (ROOT / pc.COMPOSE_RELPATH).read_text()
        )
        self.host_root = self.base / "host models"
        self.host_root.mkdir()
        (self.host_root / "RadixArk-Qwen3.8-Flash-Next-NVFP4").mkdir()
        (self.host_root / "Qwen3.8-27B-FP8").mkdir()
        (self.host_root / "Qwen3.8-27B-DFlash2").mkdir()
        self.env_dir = self.repo / "docker" / "pennyroyal"
        self.env_file = self.env_dir / ".env"

    def container_plan(
        self,
        values: dict[str, str],
        profile: str = "next",
        environ: dict[str, str] | None = None,
        adopt_generated: bool = True,
    ) -> pc.Plan:
        self.env_file.write_text(
            pc.serialize_env(
                [("", sorted(values.items()))],
                header=(f"{pc.PROFILE_KEY}={pc.quote_value(profile)}",),
            )
        )
        config = pc.load_config("container", self.env_file, environ or {}, self.repo)
        return pc.build_plan(
            "container",
            config,
            environ or {},
            repo_root=self.repo,
            adopt_generated=adopt_generated,
        )

    def base_values(self) -> dict[str, str]:
        (self.base / "cache").mkdir(exist_ok=True)
        (self.base / "nixl").mkdir(exist_ok=True)
        return {
            "HOST_MODELS_ROOT": str(self.host_root),
            "HOST_CACHE_BASE": str(self.base / "cache"),
            "HOST_NIXL_STORAGE_BASE": str(self.base / "nixl"),
            "LAUNCH_DIR": str(self.base / "launch out"),
        }

    def generated(self, plan: pc.Plan) -> dict[Path, str]:
        """The ordinary files a saved container setup would write."""
        return dict(pc.container_launch_files(plan))

    def run_printed_command(self, plan: pc.Plan) -> list[str]:
        """Run the printed command for real, with a docker that only records.

        The generated run.sh is the file an operator starts, so the command the
        plan prints must reach docker with exactly the validated image, mounts,
        port and GPU. The ambient shell deliberately lacks the saved keys (see
        LAUNCH_ENV_KEYS), so nothing but the printed command can supply them.
        No daemon, model or GPU is involved here.
        """
        # A save only ever writes fresh paths, so each printed-command check
        # starts from an empty folder (several checks reuse one base).
        if plan.launch_dir is not None and plan.launch_dir.exists():
            shutil.rmtree(plan.launch_dir)
        pc.write_container_files(plan)
        bin_dir, capture = docker_stub(self.base)
        env = {
            key: value
            for key, value in os.environ.items()
            if key not in LAUNCH_ENV_KEYS
        }
        env.update(
            {
                "PATH": f"{bin_dir}:{os.environ['PATH']}",
                "DOCKER_CAPTURE": str(capture),
                "HOME": str(self.base / "isolated-home"),
            }
        )
        run = subprocess.run(
            plan.next_command,
            shell=True,
            cwd="/",
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        return capture.read_text().splitlines()

    def test_default_target_follows_the_selected_profile(self):
        plan = self.container_plan(self.base_values(), profile="next")
        self.assertEqual(
            plan.env["TARGET_MODEL"], "/models/RadixArk-Qwen3.8-Flash-Next-NVFP4"
        )
        self.assertEqual(
            Path(plan.argv[plan.argv.index("--startup") + 1]).name,
            "start-flash-next-frspec.sh",
        )
        plan = self.container_plan(self.base_values(), profile="next-plain")
        self.assertEqual(
            Path(plan.argv[plan.argv.index("--startup") + 1]).name,
            "start-flash-next.sh",
        )
        self.assertEqual(
            Path(plan.argv[plan.argv.index("--nixl-config") + 1]).name,
            "nixl-posix.toml",
        )
        self.assertNotIn("DRAFT_MODEL", plan.env)
        plan = self.container_plan(self.base_values(), profile="27b")
        self.assertEqual(plan.env["TARGET_MODEL"], "/models/Qwen3.8-27B-FP8")
        self.assertEqual(plan.env["DRAFT_MODEL"], "/models/Qwen3.8-27B-DFlash2")
        self.assertEqual(plan.errors, [])

    def test_explicit_paths_always_win_over_profile_defaults(self):
        values = {**self.base_values(), "TARGET_MODEL": "/models/Qwen3.8-27B-FP8"}
        plan = self.container_plan(values, profile="next")
        self.assertEqual(plan.env["TARGET_MODEL"], "/models/Qwen3.8-27B-FP8")

    def test_online_fp8_forwarding_only_carries_concrete_choices(self):
        # Default: nothing saved, so the generated run.sh forwards no opt-out
        # and the container starts with automatic selection.
        plan = self.container_plan(self.base_values())
        self.assertNotIn("SGLANG_SM120_ONLINE_MXFP8", plan.env)
        run_text = self.generated(plan)[plan.launch_dir / "run.sh"]
        self.assertNotIn("SGLANG_SM120_ONLINE_MXFP8", run_text)
        # A saved explicit opt-out survives generated native and container
        # launches unchanged.
        values = {**self.base_values(), "SGLANG_SM120_ONLINE_MXFP8": "false"}
        plan = self.container_plan(values)
        self.assertEqual(plan.env["SGLANG_SM120_ONLINE_MXFP8"], "false")
        run_text = self.generated(plan)[plan.launch_dir / "run.sh"]
        self.assertIn("-e SGLANG_SM120_ONLINE_MXFP8=false", run_text)
        plan = self.container_plan(
            {**self.base_values(), "SGLANG_SM120_ONLINE_MXFP8": "true"}
        )
        run_text = self.generated(plan)[plan.launch_dir / "run.sh"]
        self.assertIn("-e SGLANG_SM120_ONLINE_MXFP8=true", run_text)

    def test_paths_outside_the_models_mount_are_rejected(self):
        values = {**self.base_values(), "TARGET_MODEL": "/srv/elsewhere/model"}
        plan = self.container_plan(values)
        self.assertIn("must live under /models/", self.messages(plan, "error"))

    def test_container_path_maps_onto_the_host_mount(self):
        values = {**self.base_values(), "TARGET_MODEL": "/models/not-on-host"}
        plan = self.container_plan(values)
        message = self.messages(plan, "error")
        self.assertIn("/models/not-on-host", message)
        self.assertIn(str(self.host_root / "not-on-host"), message)

    def test_relative_host_paths_are_rejected(self):
        values = {**self.base_values(), "HOST_MODELS_ROOT": "relative/models"}
        plan = self.container_plan(values)
        self.assertIn("absolute host path", self.messages(plan, "error"))

    def test_launch_command_names_the_generated_run_sh_and_its_options(self):
        plan = self.container_plan(self.base_values(), profile="27b")
        launch_dir = self.base / "launch out"
        self.assertEqual(Path(plan.argv[0]), launch_dir / "run.sh")
        for option, wanted in (
            ("--startup", str(launch_dir / "config" / "start-27b-dflash2.sh")),
            ("--image", pc.DEFAULT_IMAGE),
            ("--models", str(self.host_root)),
            ("--cache", str(self.base / "cache")),
            ("--port", "8001"),
            ("--gpu", "0"),
            ("--user", "1000:1000"),
            ("--nixl-root", str(self.base / "nixl")),
            ("--nixl-config", str(launch_dir / "config" / "nixl-posix.toml")),
        ):
            self.assertEqual(plan.argv[plan.argv.index(option) + 1], wanted, option)
        # The printed command is exactly that argv: run.sh options beat its own
        # settings, so the launch cannot drift onto an ambient value.
        self.assertEqual(shlex.split(plan.next_command), plan.argv)
        self.assertEqual(plan.env["PENNYROYAL_PROFILE"], "27b")
        self.assertEqual(plan.env["TARGET_MODEL"], "/models/Qwen3.8-27B-FP8")
        # No release number is pinned in the tests: the generated run.sh
        # must carry whatever the default and the saved file resolve to.
        self.assertIn(
            pc.DEFAULT_IMAGE, self.generated(plan)[self.base / "launch out" / "run.sh"]
        )

    def test_printed_command_reaches_docker_with_the_validated_launch(self):
        plan = self.container_plan(
            {**self.base_values(), "PENNYROYAL_PORT": "8099", "NVIDIA_GPU": "1"},
            environ={"HOST_MODELS_ROOT": "/bad/ambient", "PENNYROYAL_PORT": "9999"},
        )
        argv = self.run_printed_command(plan)
        self.assertEqual(argv[0], "run")
        self.assertEqual(argv[argv.index("--user") + 1], "1000:1000")
        self.assertEqual(argv[argv.index("--publish") + 1], "8099:8001")
        self.assertEqual(argv[argv.index("--gpus") + 1], '"device=1"')
        volumes = [
            argv[item_index + 1]
            for item_index, item in enumerate(argv)
            if item == "--volume"
        ]
        self.assertEqual(
            volumes,
            [
                f"{self.base / 'launch out' / 'config'}:/config:ro",
                f"{self.host_root}:/models:ro",
                f"{self.base / 'cache'}:/cache",
                f"{self.base / 'nixl'}:/nixl",
            ],
        )
        self.assertNotIn("/bad/ambient", " ".join(argv))
        self.assertEqual(
            argv[-3:], ["exec", "bash", "/config/start-flash-next-frspec.sh"]
        )

    # --- the two-GPU preflight, container side ------------------------------

    def test_tp2_on_one_reserved_device_is_refused_before_the_launch(self):
        plan = self.container_plan({**self.base_values(), "TP_SIZE": "2"})
        errors = plan.errors
        self.assertEqual([issue.key for issue in errors], ["NVIDIA_GPU"])
        self.assertFalse(errors[0].overridable)
        message = errors[0].message
        self.assertIn("TP_SIZE=2 needs 2 distinct GPU device(s)", message)
        self.assertIn("but NVIDIA_GPU=0 names 1", message)
        self.assertIn("the generated run.sh reserves exactly this list", message)

    def test_valid_tp2_pair_reaches_docker_as_one_reserved_device_list(self):
        # The normal generated launch, on the model's default scales: the saved
        # pair has to survive to docker as the single device list run.sh builds.
        plan = self.container_plan(
            {
                **self.base_values(),
                "TP_SIZE": "2",
                "NVIDIA_GPU": "0,1",
                "PENNY_MOE_RUNNER_BACKEND": "flashinfer_sm12x_nvfp4",
            }
        )
        self.assertEqual(plan.errors, [])
        self.assertEqual(plan.argv[plan.argv.index("--gpu") + 1], "0,1")
        run_sh = self.generated(plan)[self.base / "launch out" / "run.sh"]
        self.assertIn("GPU=0,1", run_sh)
        startup = self.generated(plan)[
            self.base / "launch out" / "config" / "start-flash-next-frspec.sh"
        ]
        self.assertIn("\nTP_SIZE=2\n", startup)
        argv = self.run_printed_command(plan)
        # docker reads --gpus as CSV, so the pair travels as one quoted item.
        self.assertEqual(argv[argv.index("--gpus") + 1], '"device=0,1"')
        self.assertIn("PENNY_MOE_RUNNER_BACKEND=flashinfer_sm12x_nvfp4", argv)

    def test_packed_scales_at_tp2_are_refused_with_the_devices_already_satisfied(self):
        plan = self.container_plan(
            {
                **self.base_values(),
                "TP_SIZE": "2",
                "NVIDIA_GPU": "0,1",
                "PENNY_MOE_RUNNER_BACKEND": pc.PACKED_MOE_RUNNER,
            }
        )
        messages = self.messages(plan, "error")
        self.assertIn("packed scales are single-rank", messages)
        self.assertNotIn("distinct GPU device(s)", messages)

    def test_one_device_with_packed_scales_still_generates_the_launch(self):
        plan = self.container_plan(
            {**self.base_values(), "PENNY_MOE_RUNNER_BACKEND": pc.PACKED_MOE_RUNNER}
        )
        self.assertEqual(plan.errors, [])
        self.assertEqual(plan.argv[plan.argv.index("--gpu") + 1], "0")
        self.assertIn(
            "PENNY_MOE_RUNNER_BACKEND=" + pc.PACKED_MOE_RUNNER,
            self.run_printed_command(plan),
        )

    # --- an existing generated folder is checked on what it froze -----------

    def regenerate(
        self,
        values: dict[str, str],
        environ: dict[str, str] | None = None,
        profile: str = "next",
    ) -> pc.Plan:
        """Write the launch files one proposal would generate, from empty."""
        plan = self.container_plan(values, profile=profile, environ=environ)
        shutil.rmtree(plan.launch_dir, ignore_errors=True)
        pc.write_container_files(plan)
        return plan

    def test_invalid_rank_fails_for_inherited_and_generated_values(self):
        values = self.base_values()
        native = self.native_plan(self.native_env(), environ={"TP_SIZE": "01"})
        container = self.container_plan(values, environ={"TP_SIZE": "01"})
        self.regenerate({**values, "NVIDIA_GPU": "0,1", "TP_SIZE": "2"})
        startup = Path(values["LAUNCH_DIR"]) / "config" / pc.STARTUP_BY_PROFILE["next"]
        text = startup.read_text()
        self.assertIn("TP_SIZE=2\n", text)
        plans = [native, container]
        for literal in ("01", ""):
            startup.write_text(text.replace("TP_SIZE=2\n", f"TP_SIZE={literal}\n", 1))
            plans.append(self.container_plan(values))
        for plan in plans:
            with self.subTest(source=plan.config.source, mode=plan.config.mode):
                self.assertTrue(
                    any(e.key == "TP_SIZE" and not e.overridable for e in plan.errors),
                    plan.errors,
                )

    def test_existing_folder_reports_profile_mismatch_before_launch(self):
        values = self.base_values()
        self.regenerate(values, profile="next-plain")
        env = {pc.MOE_RUNNER_KEY: pc.PACKED_MOE_RUNNER}
        plan = self.container_plan(values, profile="next", environ=env)
        message = self.messages(plan, "error")
        self.assertIn(pc.STARTUP_BY_PROFILE["next-plain"], message)
        self.assertIn("regenerate", message)
        proposal = pc.build_plan(
            "container", plan.config, env, repo_root=self.repo, adopt_generated=False
        )
        self.assertEqual(proposal.errors, [])

    def test_a_generated_folder_is_judged_on_the_topology_it_froze(self):
        # The review's repro: a pair saved with TP_SIZE inherited and the expert
        # scales left unsaid. The startup file froze TP_SIZE=2 and run.sh
        # emitted no selector, so the launcher does forward a later packed
        # export at two ranks -- which the settings file, silent about both,
        # cannot say on its own.
        values = {**self.base_values(), "NVIDIA_GPU": "0,1"}
        self.regenerate(values, environ={"TP_SIZE": "2"})
        reloaded = self.container_plan(
            values, environ={"PENNY_MOE_RUNNER_BACKEND": pc.PACKED_MOE_RUNNER}
        )
        self.assertEqual(reloaded.origins["TP_SIZE"], "generated launch files")
        errors = reloaded.errors
        self.assertEqual([issue.key for issue in errors], ["TP_SIZE"])
        self.assertIn("packed scales are single-rank", errors[0].message)
        # The folder emitted no selector, so the launcher really does forward the
        # caller's value, and a selector added to the settings file afterwards
        # changes nothing about this folder -- both say "your shell".
        self.assertIn("run.sh forwards it from your shell", errors[0].message)
        self.assertEqual(
            reloaded.origins["PENNY_MOE_RUNNER_BACKEND"],
            "inherited by the generated launcher",
        )
        self.assertEqual(
            self.container_plan(
                {**values, "PENNY_MOE_RUNNER_BACKEND": ""},
                environ={"PENNY_MOE_RUNNER_BACKEND": pc.PACKED_MOE_RUNNER},
            ).errors,
            errors,
        )
        # A check that read only the settings file would have called this TP1:
        # the same file pointed at a folder that does not exist yet is ready.
        self.assertEqual(
            self.container_plan(
                {**values, "LAUNCH_DIR": str(self.base / "no folder here")}
            ).errors,
            [],
        )

    def test_a_saved_selector_does_not_condemn_a_folder_that_never_emitted_it(self):
        # Same folder, nothing exported this time. run.sh adds no -e for a name
        # its own arguments do not state, so a selector that only the settings
        # file carries cannot reach that launch; a proposed regeneration emits it,
        # and that set is the one that has to be refused.
        values = {**self.base_values(), "NVIDIA_GPU": "0,1"}
        self.regenerate(values, environ={"TP_SIZE": "2"})
        saved = {**values, "PENNY_MOE_RUNNER_BACKEND": pc.PACKED_MOE_RUNNER}
        existing = self.container_plan(saved, environ={"TP_SIZE": "2"})
        self.assertEqual(existing.errors, [])
        self.assertEqual(existing.env["PENNY_MOE_RUNNER_BACKEND"], "", existing.env)
        self.assertEqual(
            existing.argv[existing.argv.index("--gpu") + 1],
            "0,1",
            "the folder's own device list is what the printed command carries",
        )
        proposed = self.container_plan(
            saved, environ={"TP_SIZE": "2"}, adopt_generated=False
        )
        self.assertIn("packed scales are single-rank", self.messages(proposed, "error"))
        self.assertIn("it is saved in", self.messages(proposed, "error"))

    def test_a_frozen_device_list_is_the_device_list_this_folder_has(self):
        # The old-folder case: what ./run.sh reserves is what it was written
        # with, so the settings file cannot be asked what this launch has. The
        # emitted TP_SIZE and GPU list are read, and a check that saw only the
        # settings would have called this file TP1 and ready.
        values = {**self.base_values(), "NVIDIA_GPU": "0", "TP_SIZE": "2"}
        self.regenerate(values)
        reloaded = self.container_plan({**self.base_values(), "NVIDIA_GPU": "0"})
        self.assertEqual(reloaded.origins["NVIDIA_GPU"], "generated launch files")
        self.assertEqual(reloaded.origins["TP_SIZE"], "generated launch files")
        self.assertIn("but NVIDIA_GPU=0 names 1", self.messages(reloaded, "error"))

    def test_a_frozen_policy_is_the_policy_this_folder_launches(self):
        # The generated folder decides its own width policy the same way it decides
        # its ranks: the settings file cannot be asked what a mounted startup
        # script froze. A folder written with no choice kept the shipped line, so
        # it stays on the policy that line names (whatever the current recipe's
        # own answer would be), and one written with a choice keeps that choice.
        values = {**self.base_values(), "PENNY_MTP_POLICY": "adaptive"}
        self.regenerate(values)
        reloaded = self.container_plan({**self.base_values(), "PENNY_MTP_POLICY": ""})
        self.assertEqual(reloaded.env["PENNY_MTP_POLICY"], "adaptive")
        self.assertEqual(reloaded.origins["PENNY_MTP_POLICY"], "generated launch files")
        self.assertIn("(from generated launch files)", "\n".join(reloaded.summary))
        # Blank that line, the shape the current recipe ships: the folder asks the
        # recipe at its own single rank, and neither the settings file's blank nor
        # a shell export talks it out of the policy the launch routes.
        startup = Path(values["LAUNCH_DIR"]) / "config" / pc.STARTUP_BY_PROFILE["next"]
        startup.write_text(
            startup.read_text().replace(
                "PENNY_MTP_POLICY=adaptive\n", "PENNY_MTP_POLICY=\n", 1
            )
        )
        reloaded = self.container_plan(
            {**self.base_values(), "PENNY_MTP_POLICY": ""},
            environ={"PENNY_MTP_POLICY": "tiered"},
        )
        self.assertEqual(reloaded.env["PENNY_MTP_POLICY"], "")
        self.assertEqual(reloaded.origins["PENNY_MTP_POLICY"], "generated launch files")
        line = [line for line in reloaded.summary if "MTP width policy" in line][0]
        self.assertIn("MTP width policy: recipe default", line)
        self.assertIn("(unset: 3.3 single-GPU FR-Spec uses fixed-w4", line)
        # The same literal typed with double quotes for the shell is that policy,
        # not a value wrapped in punctuation: the quotes are quoting, the name is
        # the name, and nothing was expanded or evaluated to find out.
        startup.write_text(
            startup.read_text().replace(
                "PENNY_MTP_POLICY=\n", 'PENNY_MTP_POLICY="fixed-w4"\n', 1
            )
        )
        reloaded = self.container_plan({**self.base_values(), "PENNY_MTP_POLICY": ""})
        self.assertEqual(reloaded.env["PENNY_MTP_POLICY"], "fixed-w4")
        self.assertIn("(from generated launch files)", "\n".join(reloaded.summary))
        # A folder that froze TP_SIZE=2 is a two-rank launch and is judged as one,
        # so the single-GPU answer never reaches it: the settings name no ranks and
        # no policy, and a folder generated that way -- whatever its own line
        # froze, the shipped policy today or a blank one tomorrow -- is a tiered
        # launch at two ranks.
        values = {
            **self.base_values(),
            "LAUNCH_DIR": str(self.base / "tp2 out"),
            "TP_SIZE": "2",
            "NVIDIA_GPU": "0,1",
        }
        self.regenerate(values)
        reloaded = self.container_plan(
            {**self.base_values(), "LAUNCH_DIR": str(self.base / "tp2 out")}
        )
        self.assertEqual(reloaded.origins["TP_SIZE"], "generated launch files")
        line = [line for line in reloaded.summary if "MTP width policy" in line][0]
        self.assertIn("tiered", line)
        self.assertNotIn("fixed-w4", line)
        # And a folder that froze a name the selector does not carry is refused
        # now, not at the first ./run.sh: that line is the launch, nothing else
        # validates it, and 'typo' has no fallback to land on.
        tp2_startup = (
            Path(values["LAUNCH_DIR"]) / "config" / pc.STARTUP_BY_PROFILE["next"]
        )
        tp2_startup.write_text(
            tp2_startup.read_text().replace(
                "PENNY_MTP_POLICY=\n", "PENNY_MTP_POLICY=typo\n", 1
            )
        )
        reloaded = self.container_plan(
            {**self.base_values(), "LAUNCH_DIR": str(self.base / "tp2 out")}
        )
        self.assertIn(
            "is not one of tiered, adaptive, fixed-w4", self.messages(reloaded, "error")
        )
        self.assertTrue(
            any(
                issue.key == "PENNY_MTP_POLICY" and not issue.overridable
                for issue in reloaded.errors
            ),
            reloaded.errors,
        )

    def test_a_frozen_tp1_folder_stays_a_tp1_folder(self):
        # The same read in the other direction: a folder written at TP1 on one
        # card is a complete TP1 launch however the settings were edited
        # afterwards, and it is the regeneration, not the check, that changes
        # what the folder runs.
        values = {**self.base_values(), "NVIDIA_GPU": "0"}
        self.regenerate(values)
        reloaded = self.container_plan({**values, "TP_SIZE": "2"})
        self.assertEqual(reloaded.errors, [])
        self.assertEqual(reloaded.argv[reloaded.argv.index("--gpu") + 1], "0")

    def test_a_device_line_that_is_not_a_frozen_literal_is_not_read(self):
        values = {**self.base_values(), "NVIDIA_GPU": "0,1"}
        self.regenerate(values, environ={"TP_SIZE": "2"})
        run_sh = self.base / "launch out" / "run.sh"
        run_sh.write_text(
            run_sh.read_text().replace("GPU=0,1", 'GPU="${MY_GPU:-0}"', 1)
        )
        reloaded = self.container_plan(values, environ={"TP_SIZE": "2"})
        self.assertEqual(reloaded.errors, [])
        self.assertNotEqual(
            reloaded.origins.get("NVIDIA_GPU"), "generated launch files"
        )

    def test_a_uuid_and_its_extension_are_not_two_devices(self):
        # Natively, an abbreviation and the longer id it is the start of cannot
        # name two cards -- CUDA resolves that prefix to one device (or none), so
        # the list cannot show a two-rank launch its ranks. Independent
        # abbreviations, and one valid device, keep working, and Docker's own
        # device ids keep their meaning.
        full = "GPU-01234567-89ab-cdef-0123-456789abcdef"
        messages = self.messages(
            self.native_plan(self.native_env(GPU=f"GPU-0123,{full}", TP_SIZE="2")),
            "error",
        )
        self.assertIn("names GPU-0123 as the start of another id", messages)
        self.assertNotIn("needs 2 distinct GPU device(s)", messages)
        self.assertEqual(
            self.native_plan(
                self.native_env(GPU=f"GPU-0123,GPU-abcde", TP_SIZE="2")
            ).errors,
            [],
            "independent abbreviations stay two devices",
        )
        self.assertEqual(self.native_plan(self.native_env(GPU=full)).errors, [])
        self.assertEqual(
            self.container_plan(
                {**self.base_values(), "TP_SIZE": "2", "NVIDIA_GPU": f"GPU-0123,{full}"}
            ).errors,
            [],
        )

    def test_a_container_device_list_keeps_docker_device_id_meaning(self):
        # Compose and `--gpus device=` name indices and UUIDs side by side, so
        # only the shared syntax and duplicate rules apply here.
        self.assertEqual(
            self.container_plan(
                {**self.base_values(), "TP_SIZE": "2", "NVIDIA_GPU": "0,GPU-abcdef"}
            ).errors,
            [],
        )
        self.assertIn(
            "names ' 1'",
            self.messages(
                self.container_plan(
                    {**self.base_values(), "TP_SIZE": "2"},
                    environ={"NVIDIA_GPU": "0, 1"},
                ),
                "error",
            ),
        )

    def test_container_blank_quota_resets_to_zero_for_the_runtime(self):
        # Same contract in the container: the generated launch gets the real
        # default so the entrypoint's parser never sees '' (which it rejects),
        # while an ambient 200 cannot override the saved reset decision.
        parse = runtime_max_cache_gb_parser()
        plan = self.container_plan(
            {**self.base_values(), "SGLANG_HICACHE_NIXL_MAX_CACHE_GB": ""},
            environ={"SGLANG_HICACHE_NIXL_MAX_CACHE_GB": "200"},
        )
        self.assertEqual(plan.env["SGLANG_HICACHE_NIXL_MAX_CACHE_GB"], "0")
        self.assertEqual(plan.forced_env["SGLANG_HICACHE_NIXL_MAX_CACHE_GB"], "0")
        self.assertEqual(
            parse(
                plan.forced_env["SGLANG_HICACHE_NIXL_MAX_CACHE_GB"],
                "SGLANG_HICACHE_NIXL_MAX_CACHE_GB",
            ),
            0.0,
        )
        # The startup script never mentions the budget, so run.sh has to carry
        # it: nothing outside the launch directory is read at container start.
        self.assertIn(
            "  -e SGLANG_HICACHE_NIXL_MAX_CACHE_GB=0",
            self.generated(plan)[self.base / "launch out" / "run.sh"],
        )
        # Human-readable summary: lines stay separate and show the reset value.
        self.assertIn(
            "NIXL disk budget: 0 GiB = no cap; the persistent NIXL "
            "cache stays enabled and keeps growing",
            plan.summary,
        )
        self.assertIn("runtime identity: 1000:1000", plan.summary)
        self.assertTrue(any(line.startswith("API port: ") for line in plan.summary))

    def test_container_blank_override_keeps_the_scripts_qualified_value(self):
        # A saved blank is 'the recipe decides': the generated startup script
        # keeps the shipped line as it ships it -- blank, which the image answers
        # for the topology -- rather than writing anything over it, and a
        # conflicting export never reaches that file either.
        plan = self.container_plan(
            {**self.base_values(), "MAX_RUNNING_REQUESTS": ""},
            environ={"MAX_RUNNING_REQUESTS": "8"},
        )
        self.assertEqual(plan.env["MAX_RUNNING_REQUESTS"], "")
        startup = self.generated(plan)[
            self.base / "launch out" / "config" / "start-flash-next-frspec.sh"
        ]
        self.assertIn("\nMAX_RUNNING_REQUESTS=\n", startup)
        self.assertNotIn("MAX_RUNNING_REQUESTS=8", startup)
        # The shipped file still states its own pair for the plain Next startup,
        # and a blank setting there is left alone in the same way.
        plain = self.generated(
            self.container_plan(
                {**self.base_values(), "MAX_RUNNING_REQUESTS": ""},
                profile="next-plain",
                environ={"MAX_RUNNING_REQUESTS": "8"},
            )
        )[self.base / "launch out" / "config" / "start-flash-next.sh"]
        self.assertIn("\nMAX_RUNNING_REQUESTS=4\n", plain)
        self.assertNotIn("MAX_RUNNING_REQUESTS=8", plain)

    def test_saved_values_win_and_ambient_values_pass_through(self):
        plan = self.container_plan(
            {**self.base_values(), "PENNYROYAL_PORT": "8123"},
            environ={"SGLANG_FORWARD_UNKNOWN_TOOLS": "false"},
        )
        self.assertEqual(plan.env["PENNYROYAL_PORT"], "8123")
        self.assertEqual(plan.env["SGLANG_FORWARD_UNKNOWN_TOOLS"], "false")

    def test_saved_root_wins_over_conflicting_ambient_env(self):
        (self.host_root / "ambient").mkdir()
        plan = self.container_plan(
            self.base_values(),
            environ={
                "HOST_MODELS_ROOT": "/bad/ambient",
                "TARGET_MODEL": "/models/ambient",
            },
        )
        # The plan validates the saved values, and the printed command must
        # force them even though the ambient shell exports the conflicting ones.
        self.assertEqual(plan.env["HOST_MODELS_ROOT"], str(self.host_root))
        self.assertEqual(plan.env["TARGET_MODEL"], "/models/ambient")
        self.assertEqual(plan.origins["HOST_MODELS_ROOT"], "saved file")
        self.assertNotIn("/bad/ambient", plan.next_command)
        argv = self.run_printed_command(plan)
        self.assertIn(f"{self.host_root}:/models:ro", argv)
        self.assertNotIn("/bad/ambient", " ".join(argv))
        startup = self.generated(plan)[
            self.base / "launch out" / "config" / "start-flash-next-frspec.sh"
        ]
        self.assertIn("TARGET_MODEL=/models/ambient", startup)

    def test_27b_profile_defaults_land_in_the_generated_startup_script(self):
        plan = self.container_plan(self.base_values(), profile="27b")
        self.assertEqual(plan.env["TARGET_MODEL"], "/models/Qwen3.8-27B-FP8")
        self.assertEqual(plan.env["DRAFT_MODEL"], "/models/Qwen3.8-27B-DFlash2")
        startup = self.generated(plan)[
            self.base / "launch out" / "config" / "start-27b-dflash2.sh"
        ]
        self.assertIn("TARGET_MODEL=/models/Qwen3.8-27B-FP8", startup)
        self.assertIn("DRAFT_MODEL=/models/Qwen3.8-27B-DFlash2", startup)
        self.assertNotIn("RadixArk", startup)
        # The host path with a space survives the generated file and docker.
        argv = self.run_printed_command(plan)
        self.assertIn(f"{self.host_root}:/models:ro", argv)

    def test_missing_compose_cli_is_detected_not_raised(self):
        # The parent host has no docker CLI at all; probing must answer
        # 'unavailable' (None) instead of raising FileNotFoundError, and honour
        # a standalone docker-compose when the docker plugin is absent.
        real = subprocess.run

        def fake(cmd, *args, **kwargs):
            if cmd[0] not in ("docker", "docker-compose"):
                return real(cmd, *args, **kwargs)
            if cmd[0] == "docker" and cmd[1:2] == ["compose"]:
                raise FileNotFoundError("docker")
            if cmd[0] == "docker":
                raise FileNotFoundError("docker")
            return real(["true"], *args[1:], **kwargs)

        with mock.patch("subprocess.run", side_effect=fake):
            self.assertEqual(compose_command(), ["docker-compose"])

        def all_missing(cmd, *args, **kwargs):
            if cmd[0] in ("docker", "docker-compose"):
                raise FileNotFoundError(cmd[0])
            return real(cmd, *args, **kwargs)

        with mock.patch("subprocess.run", side_effect=all_missing):
            self.assertIsNone(compose_command())

    def test_manual_compose_operation_still_works(self):
        # Without the prefix, Compose uses .env then compose.yaml defaults,
        # which is the documented manual path; we must not rewrite the file.
        compose = compose_command()
        if compose is None:
            self.skipTest("docker compose CLI not installed on this host")
        self.container_plan(self.base_values(), profile="27b")
        # The fixture compose.yaml is a stub, so point at the real repo file to
        # prove manual operation resolves the same .env without any prefix.
        run = subprocess.run(
            compose
            + [
                "--env-file",
                str(self.env_file),
                "-f",
                str(ROOT / pc.COMPOSE_RELPATH),
                "config",
            ],
            capture_output=True,
            text=True,
            check=False,
            cwd=str(ROOT),
            env={
                **{
                    key: value
                    for key, value in os.environ.items()
                    if key not in LAUNCH_ENV_KEYS
                },
                "HOST_MODELS_ROOT": str(self.host_root),
                "HOST_CACHE_BASE": str(self.host_root),
                "HOST_NIXL_STORAGE_BASE": str(self.host_root),
            },
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn(str(self.host_root), run.stdout)
        # The compose file still defaults DRAFT_MODEL to the optional
        # next-dflash2 profile's draft; the 27b command above still overrides
        # everything it saves.
        self.assertIn("/models/incoai-Qwen3.8-Flash-Next-DFlash2", run.stdout)

    def test_compose_asks_an_image_to_prove_it_carries_the_selector(self):
        # An image only runs the launch code it was built with, so a bare `docker compose
        # up` that names an expert-scale selector has no newer file in a position to
        # object: the request has to travel on the command itself. The marker is what an
        # image without the selector refuses and an image with it consumes, and a launch
        # that named no selector gets the command line it always got.
        compose = compose_command()
        if compose is None:
            self.skipTest("docker compose CLI not installed on this host")

        def rendered(**extra):
            run = subprocess.run(
                compose + ["-f", str(ROOT / pc.COMPOSE_RELPATH), "config"],
                capture_output=True,
                text=True,
                check=False,
                cwd=str(ROOT),
                env={
                    **{
                        key: value
                        for key, value in os.environ.items()
                        if key not in LAUNCH_ENV_KEYS
                    },
                    "HOST_MODELS_ROOT": str(self.host_root),
                    "HOST_CACHE_BASE": str(self.host_root),
                    "HOST_NIXL_STORAGE_BASE": str(self.host_root),
                    "TARGET_MODEL": "/models/penny-model",
                    **extra,
                },
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            return yaml.safe_load(run.stdout)["services"]["pennyroyal"]["command"]

        self.assertEqual(rendered(), ["next"])
        # The documented default of the passthrough line: an empty value is no selection.
        self.assertEqual(rendered(PENNY_MOE_RUNNER_BACKEND=""), ["next"])
        self.assertEqual(rendered(PENNYROYAL_PROFILE="next-plain"), ["next-plain"])
        for selector in ("flashinfer_sm12x_nvfp4", "flashinfer_sm12x_nvfp4_penny"):
            self.assertEqual(
                rendered(PENNY_MOE_RUNNER_BACKEND=selector),
                ["next", "--moe-scale-selector"],
            )

    def test_models_root_needs_readability_not_writability(self):
        readonly_root = self.base / "readonly models"
        for name in (
            "RadixArk-Qwen3.8-Flash-Next-NVFP4",
            "Qwen3.8-27B-FP8",
            "Qwen3.8-27B-DFlash2",
        ):
            (readonly_root / name).mkdir(parents=True)
        os.chmod(readonly_root, 0o500)  # r-x: mounted read-only anyway
        values = {**self.base_values(), "HOST_MODELS_ROOT": str(readonly_root)}
        plan = self.container_plan(values)
        try:
            self.assertEqual(plan.errors, [])
        finally:
            os.chmod(readonly_root, 0o700)

    def test_cache_ownership_mismatch_is_reported_concretely(self):
        foreign = self.base / "foreign cache"
        foreign.mkdir()
        os.chmod(foreign, 0o755)
        owner = pc.path_owner(str(foreign))
        # As the configuring user the directory is writable, so the plan reports
        # the container identity assumption instead of silently trusting or
        # rejecting it, and never chowns or sudos.
        plan = self.container_plan(
            {
                **self.base_values(),
                "HOST_CACHE_BASE": str(foreign),
                "USER_ID": "65534",
                "GROUP_ID": "65534",
            }
        )
        self.assertEqual(plan.errors, [])
        message = self.messages(plan, "warn")
        self.assertIn("65534:65534", message)
        self.assertIn(owner, message)
        self.assertIn("chown", message)

    def test_native_caches_checked_against_this_account_only(self):
        # Native launches run as the current user, so no container-identity
        # wording ever appears there.
        plan = self.native_plan(self.native_env())
        self.assertEqual(self.messages(plan, "warn"), "")

    def test_printed_native_command_equals_the_validated_plan(self):
        # A launcher run from an unrelated directory with explicit --config and
        # --profile must print a command that reloads exactly this plan.
        self.write_native_config(self.native_env())
        run = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "penny_config.py"),
                "--mode",
                "native",
                "--config",
                str(self.config_path),
                "--profile",
                "27b",
                "--show-config",
            ],
            capture_output=True,
            text=True,
            check=False,
            cwd="/",
        )
        self.assertIn("next command:", run.stdout)
        printed = run.stdout.split("next command:")[1].strip().splitlines()[0]
        self.assertEqual(
            shlex.split(printed),
            [
                str(self.repo / "run-penny"),
                "--config",
                str(self.config_path.absolute()),
                "--profile",
                "27b",
            ],
        )

    def test_relative_selected_config_is_resolved_once(self):
        # A relative --config (or PENNYROYAL_CONFIG) must be resolved at load,
        # so the file the plan names and validates is the same one a later cwd
        # would not find.
        self.env_file.write_text(
            pc.serialize_env(
                [("basic", list(self.base_values().items()))],
                header=(f"{pc.PROFILE_KEY}=next",),
            )
        )
        import contextlib

        with contextlib.chdir(self.env_dir):
            config = pc.load_config("container", Path(".env"), {}, self.repo)
            plan = pc.build_plan("container", config, {}, repo_root=self.repo)
        self.assertEqual(config.path, self.env_file)
        self.assertIn(str(self.env_file), "\n".join(plan.summary))
        argv = self.run_printed_command(plan)
        self.assertIn(f"{self.host_root}:/models:ro", argv)

    def test_missing_env_file_is_a_warning_not_a_crash(self):
        config = pc.load_config("container", self.env_dir / ".env", {}, self.repo)
        plan = pc.build_plan("container", config, {}, repo_root=self.repo)
        self.assertIn("not exist yet", self.messages(plan, "warn"))
        # Nothing generated yet is a note about the next step, not an error:
        # the only errors are the roots this fixture never set.
        self.assertIn("no generated launch yet", self.messages(plan, "warn"))
        self.assertEqual(
            {issue.key for issue in plan.errors},
            {"HOST_MODELS_ROOT", "HOST_CACHE_BASE", "HOST_NIXL_STORAGE_BASE"},
        )

    # --- WSL2 host-memory workaround (SGLANG_HICACHE_TORCH_PINNED_ALLOC) -----
    # The manual compose path forwards this knob with ${VAR:-false}; the
    # ordinary generated launch has to honour the same precedence and hand
    # the value to docker itself (run.sh owns the -e forwarding), which the
    # docker-stub suite proves reaches the launched container.

    def test_saved_wsl2_flag_reaches_the_generated_container_environment(self):
        plan = self.container_plan(
            {**self.base_values(), "SGLANG_HICACHE_TORCH_PINNED_ALLOC": "true"},
            environ={"SGLANG_HICACHE_TORCH_PINNED_ALLOC": "false"},
        )
        # The saved file wins over the inherited shell value...
        self.assertEqual(plan.env["SGLANG_HICACHE_TORCH_PINNED_ALLOC"], "true")
        self.assertEqual(plan.forced_env["SGLANG_HICACHE_TORCH_PINNED_ALLOC"], "true")
        # ...and the generated run.sh forwards exactly that to the container.
        run_sh = self.generated(plan)[self.base / "launch out" / "run.sh"]
        self.assertIn("  -e SGLANG_HICACHE_TORCH_PINNED_ALLOC=true\n", run_sh)
        self.assertIn(
            "SGLANG_HICACHE_TORCH_PINNED_ALLOC=true", self.run_printed_command(plan)
        )

    def test_explicit_false_wsl2_flag_beats_an_inherited_true(self):
        plan = self.container_plan(
            {**self.base_values(), "SGLANG_HICACHE_TORCH_PINNED_ALLOC": "false"},
            environ={"SGLANG_HICACHE_TORCH_PINNED_ALLOC": "true"},
        )
        self.assertEqual(plan.env["SGLANG_HICACHE_TORCH_PINNED_ALLOC"], "false")
        run_sh = self.generated(plan)[self.base / "launch out" / "run.sh"]
        self.assertIn("  -e SGLANG_HICACHE_TORCH_PINNED_ALLOC=false\n", run_sh)
        self.assertNotIn("  -e SGLANG_HICACHE_TORCH_PINNED_ALLOC=true\n", run_sh)
        self.assertIn(
            "SGLANG_HICACHE_TORCH_PINNED_ALLOC=false", self.run_printed_command(plan)
        )

    def test_unset_wsl2_flag_keeps_the_inherited_value_or_the_off_default(self):
        # Not saved at all: the inherited value is carried to the container.
        plan = self.container_plan(
            self.base_values(), environ={"SGLANG_HICACHE_TORCH_PINNED_ALLOC": "true"}
        )
        self.assertEqual(plan.env["SGLANG_HICACHE_TORCH_PINNED_ALLOC"], "true")
        run_sh = self.generated(plan)[self.base / "launch out" / "run.sh"]
        self.assertIn("  -e SGLANG_HICACHE_TORCH_PINNED_ALLOC=true\n", run_sh)
        # Nothing saved and nothing inherited: the documented off default.
        plan = self.container_plan(self.base_values())
        self.assertEqual(plan.env["SGLANG_HICACHE_TORCH_PINNED_ALLOC"], "false")
        self.assertEqual(
            plan.origins["SGLANG_HICACHE_TORCH_PINNED_ALLOC"], "utility default"
        )
        run_sh = self.generated(plan)[self.base / "launch out" / "run.sh"]
        self.assertIn("  -e SGLANG_HICACHE_TORCH_PINNED_ALLOC=false\n", run_sh)

    def test_saved_blank_wsl2_flag_resets_to_off_and_suppresses_the_shell(self):
        plan = self.container_plan(
            {**self.base_values(), "SGLANG_HICACHE_TORCH_PINNED_ALLOC": ""},
            environ={"SGLANG_HICACHE_TORCH_PINNED_ALLOC": "true"},
        )
        self.assertEqual(plan.env["SGLANG_HICACHE_TORCH_PINNED_ALLOC"], "false")
        self.assertIn(
            "documented default", plan.origins["SGLANG_HICACHE_TORCH_PINNED_ALLOC"]
        )
        run_sh = self.generated(plan)[self.base / "launch out" / "run.sh"]
        self.assertIn("  -e SGLANG_HICACHE_TORCH_PINNED_ALLOC=false\n", run_sh)

    def test_an_explicit_dflash2_save_generates_the_routed_launch(self):
        # A saved explicit next-dflash2 choice survives the default change:
        # the generated launch is still the routed DFlash2 pair — run.sh
        # points at its startup file with the release default image, and that
        # file carries the qualified width, FR-Spec map, policy and graph
        # settings — with the retired block-width knob gone.
        (self.host_root / "incoai-Qwen3.8-Flash-Next-DFlash2").mkdir()
        plan = self.container_plan(self.base_values(), profile="next-dflash2")
        self.assertEqual([i.message for i in plan.errors], [])
        files = self.generated(plan)
        run_sh = files[self.base / "launch out" / "run.sh"]
        self.assertIn(
            'STARTUP="$SCRIPT_DIR/config/start-flash-next-dflash2.sh"', run_sh
        )
        self.assertIn(pc.DEFAULT_IMAGE, run_sh)
        startup = files[
            self.base / "launch out" / "config" / "start-flash-next-dflash2.sh"
        ]
        self.assertIn("--speculative-token-map", startup)
        self.assertIn("--speculative-adaptive", startup)
        self.assertIn("--disable-prefill-cuda-graph", startup)
        self.assertNotIn("--cuda-graph-bs", startup)
        self.assertNotIn("SPECULATIVE_NUM_DRAFT_TOKENS", startup)
        # The draft path the generated file states is the Flash-Next draft.
        self.assertIn("DRAFT_MODEL=/models/incoai-Qwen3.8-Flash-Next-DFlash2", startup)

    def test_a_saved_block_width_is_named_not_ignored(self):
        # 3.0-era files may carry SPECULATIVE_NUM_DRAFT_TOKENS for this profile.
        # Routing has no such knob, so the plan refuses it with a reason.
        (self.host_root / "incoai-Qwen3.8-Flash-Next-DFlash2").mkdir()
        plan = self.container_plan(
            {**self.base_values(), "SPECULATIVE_NUM_DRAFT_TOKENS": "4"},
            profile="next-dflash2",
        )
        messages = self.messages(plan, "error")
        self.assertIn("SPECULATIVE_NUM_DRAFT_TOKENS=4", messages)
        self.assertIn("is not a setting of the next-dflash2 profile", messages)


class MMPreprocessCachePlanTests(FixtureMixin):
    """One optional pair of settings, default off, on both launch routes.

    The runtime takes --mm-preprocess-cache-dir only together with a positive
    --mm-preprocess-cache-size-mb, and keeps the existing per-worker cache when
    the budget arrives on its own (0 included, which turns that cache off). The
    plan has to agree with both rules whether the value was saved or inherited,
    and the summary has to state the unit, because the neighbouring HiCache
    setting counts decimal GB and the NIXL budget counts GiB.
    """

    setUp = ContainerPlanTests.setUp
    container_plan = ContainerPlanTests.container_plan
    base_values = ContainerPlanTests.base_values
    generated = ContainerPlanTests.generated

    def test_nothing_saved_changes_nothing(self):
        for mode in ("native", "container"):
            with self.subTest(mode=mode):
                plan = (
                    self.native_plan(self.native_env())
                    if mode == "native"
                    else self.container_plan(self.base_values())
                )
                self.assertEqual([i.message for i in plan.errors], [])
                for name in (pc.MM_CACHE_DIR_KEY, pc.MM_CACHE_SIZE_KEY):
                    self.assertNotIn(name, plan.env)
                self.assertIn("image preprocessing cache: off", "\n".join(plan.summary))

    def test_a_saved_pair_survives_the_save_reload_and_names_its_units(self):
        # A directory with a space and a $ is the case the reader is judged on:
        # the same value has to come back out of the file it wrote.
        values = {
            pc.MM_CACHE_DIR_KEY: "/dev/shm/mm cache $work",
            pc.MM_CACHE_SIZE_KEY: "512",
        }
        plan = self.native_plan({**self.native_env(), **values})
        self.assertEqual([i.message for i in plan.errors], [])
        self.assertEqual(plan.env[pc.MM_CACHE_DIR_KEY], "/dev/shm/mm cache $work")
        self.assertEqual(plan.env[pc.MM_CACHE_SIZE_KEY], "512")
        line = next(line for line in plan.summary if "preprocessing cache" in line)
        self.assertIn("shared at '/dev/shm/mm cache $work'", line)
        self.assertIn("512 MiB budget (1 MiB = 1024*1024 bytes", line)
        self.assertIn("a different number needs a fresh directory", line)
        reloaded = pc.load_config("native", self.config_path, {}, self.repo)
        self.assertEqual(
            reloaded.values[pc.MM_CACHE_DIR_KEY], "/dev/shm/mm cache $work"
        )

    def test_a_budget_on_its_own_is_still_the_per_worker_cache(self):
        for budget in ("0", "256"):
            with self.subTest(budget=budget):
                plan = self.native_plan(
                    {**self.native_env(), pc.MM_CACHE_SIZE_KEY: budget}
                )
                self.assertEqual([i.message for i in plan.errors], [])
                self.assertEqual(plan.env[pc.MM_CACHE_SIZE_KEY], budget)
                line = next(
                    line for line in plan.summary if "preprocessing cache" in line
                )
                self.assertIn(f"{budget} MiB split across the tokenizer workers", line)
                self.assertIn("no shared directory", line)

    def test_a_directory_needs_a_positive_budget_from_either_source(self):
        cases = (
            # saved values, inherited environment, the error the plan must name
            ({pc.MM_CACHE_DIR_KEY: "/dev/shm/mm"}, {}, "needs a positive"),
            (
                {pc.MM_CACHE_DIR_KEY: "/dev/shm/mm", pc.MM_CACHE_SIZE_KEY: "0"},
                {pc.MM_CACHE_SIZE_KEY: "2048"},
                "needs a positive",
            ),
            (
                {
                    pc.MM_CACHE_DIR_KEY: "/dev/shm/mm",
                    pc.MM_CACHE_SIZE_KEY: "",
                },
                {pc.MM_CACHE_SIZE_KEY: "2048"},
                "needs a positive",
            ),
            # An inherited value is never validated on the way in, so a negative
            # one has to be refused by the plan rather than reaching the server,
            # with the same rule the launcher helper applies to it.
            (
                {pc.MM_CACHE_DIR_KEY: "/dev/shm/mm"},
                {pc.MM_CACHE_SIZE_KEY: "-512"},
                "whole number of MiB",
            ),
            (
                {pc.MM_CACHE_DIR_KEY: "relative/mm"},
                {pc.MM_CACHE_SIZE_KEY: "512"},
                "must be an absolute directory",
            ),
            ({}, {pc.MM_CACHE_SIZE_KEY: "many"}, "must be a whole number of MiB"),
        )
        for saved, environ, reason in cases:
            with self.subTest(saved=saved, environ=environ):
                plan = self.native_plan({**self.native_env(), **saved}, environ=environ)
                self.assertIn(reason, self.messages(plan, "error"))

    def test_an_inherited_pair_reaches_the_recipe_and_a_saved_blank_suppresses_it(self):
        inherited = self.native_plan(
            self.native_env(),
            environ={
                pc.MM_CACHE_DIR_KEY: "/cache/inherited",
                pc.MM_CACHE_SIZE_KEY: "1024",
            },
        )
        self.assertEqual([i.message for i in inherited.errors], [])
        self.assertEqual(inherited.env[pc.MM_CACHE_DIR_KEY], "/cache/inherited")
        self.assertEqual(
            inherited.origins[pc.MM_CACHE_DIR_KEY], "inherited environment"
        )
        # Saving the directory blank is a decision to stay off, and it holds even
        # against an exported budget: nothing is forwarded but the blank.
        cleared = self.native_plan(
            {
                **self.native_env(),
                pc.MM_CACHE_DIR_KEY: "",
                pc.MM_CACHE_SIZE_KEY: "",
            },
            environ={
                pc.MM_CACHE_DIR_KEY: "/cache/inherited",
                pc.MM_CACHE_SIZE_KEY: "1024",
            },
        )
        self.assertEqual([i.message for i in cleared.errors], [])
        self.assertEqual(cleared.env[pc.MM_CACHE_DIR_KEY], "")
        self.assertEqual(cleared.env[pc.MM_CACHE_SIZE_KEY], "")
        self.assertIn("image preprocessing cache: off", "\n".join(cleared.summary))

    def test_the_container_says_the_pair_in_the_file_the_launch_reads(self):
        plan = self.container_plan(
            {
                **self.base_values(),
                pc.MM_CACHE_DIR_KEY: "/cache/mm work",
                pc.MM_CACHE_SIZE_KEY: "2048",
            }
        )
        self.assertEqual([i.message for i in plan.errors], [])
        startup = self.generated(plan)[
            self.base / "launch out" / "config" / "start-flash-next-frspec.sh"
        ]
        self.assertIn("PENNY_MM_PREPROCESS_CACHE_DIR='/cache/mm work'", startup)
        self.assertIn("PENNY_MM_PREPROCESS_CACHE_SIZE_MB=2048", startup)
        self.assertIn(
            "image preprocessing cache: shared at '/cache/mm work' inside the "
            "container",
            "\n".join(plan.summary),
        )
        # Only /cache and /dev/shm are writable places a container launch has
        # already provided, so anywhere else is named rather than assumed.
        elsewhere = self.container_plan(
            {
                **self.base_values(),
                pc.MM_CACHE_DIR_KEY: "/tmp/mm",
                pc.MM_CACHE_SIZE_KEY: "2048",
            }
        )
        self.assertIn(
            "is not under /cache or /dev/shm", self.messages(elsewhere, "warn")
        )
        self.assertEqual([i.message for i in elsewhere.errors], [])

    def pair_refusal(self, directory: str, budget: str, route: str) -> str:
        """What the plan says about one pair, saved or straight from the shell."""
        values = {pc.MM_CACHE_DIR_KEY: directory, pc.MM_CACHE_SIZE_KEY: budget}
        try:
            if route == "saved":
                plan = self.native_plan({**self.native_env(), **values})
            else:
                # Nothing saved: the values reach the plan from the environment,
                # where resolve() trims them and the launcher helper does not.
                plan = self.native_plan(self.native_env(), environ=values)
        except pc.ConfigError as exc:  # refused while the file was read
            return str(exc)
        return "\n".join(issue.message for issue in plan.issues)

    def test_the_plan_and_the_shared_helper_accept_the_same_values(self):
        # The helper is what every launch path runs, so the plan has to refuse and
        # accept exactly what it does, from either source, including values
        # resolution would trim: a leading space is not the directory a recipe
        # receives when the value was exported rather than saved.
        cases = (
            # directory, budget, the phrase both sides must produce (None = accepted)
            ("/dev/shm/test", "512", None),
            ("/dev/shm/test", "001", None),  # leading zeros are still whole MiB
            ("/dev/shm/test", "0", "needs a positive"),
            ("/dev/shm/test", "000", "needs a positive"),
            # Bash arithmetic is signed 64-bit; a budget beyond it is still a
            # positive number of MiB, and both sides have to say so.
            ("/dev/shm/test", "9223372036854775808", None),
            ("/dev/shm/test", "", "needs a positive"),
            ("/dev/shm/test", "many", "whole number of MiB"),
            ("/dev/shm/test", "1.5", "whole number of MiB"),
            ("/dev/shm/test", "-512", "whole number of MiB"),
            ("relative/test", "512", "must be an absolute directory"),
            (" /dev/shm/test", "512", "must not have leading or trailing spaces"),
            ("/dev/shm/test ", "512", "must not have leading or trailing spaces"),
            (" ", "512", "must not have leading or trailing spaces"),
            ("/dev/shm/test", " 512", "must not have leading or trailing spaces"),
        )
        for directory, budget, reason in cases:
            for route in ("saved", "inherited"):
                with self.subTest(directory=directory, budget=budget, route=route):
                    refusal = self.pair_refusal(directory, budget, route)
                    helper = run_helper(directory=directory, budget=budget)
                    if reason is None:
                        self.assertEqual("", refusal)
                        self.assertEqual(
                            [
                                "--mm-preprocess-cache-dir",
                                directory,
                                "--mm-preprocess-cache-size-mb",
                                budget,
                            ],
                            helper["args"],
                            helper,
                        )
                    else:
                        self.assertIn(reason, refusal)
                        self.assertTrue(helper["failed"], helper)
                        self.assertIn(reason, helper["stderr"])
        # A budget on its own is the legacy per-worker shape on both sides.
        for budget, reason in (
            ("0", None),
            ("256", None),
            ("007", None),
            (" 512", "spaces"),
        ):
            for route in ("saved", "inherited"):
                with self.subTest(budget=budget, route=route):
                    refusal = self.pair_refusal("", budget, route)
                    helper = run_helper(budget=budget)
                    if reason is None:
                        self.assertEqual("", refusal)
                        self.assertEqual(
                            ["--mm-preprocess-cache-size-mb", budget],
                            helper["args"],
                            helper,
                        )
                    else:
                        self.assertIn(reason, refusal)
                        self.assertTrue(helper["failed"], helper)
                        self.assertIn(reason, helper["stderr"])

    def test_the_mounted_startup_file_is_compared_with_the_pair_in_use(self):
        # In a container the mounted startup file decides this pair, so the check has
        # to read its two literal lines and say what differs, instead of reporting a
        # cache the launch would not use or staying silent about one it cannot see.
        shipped = ROOT / pc.LAUNCH_RELPATH / "config" / "start-flash-next-frspec.sh"
        values = self.base_values()
        ambient = {
            pc.MM_CACHE_DIR_KEY: "/cache/hand-edit",
            pc.MM_CACHE_SIZE_KEY: "512",
        }
        for label, text_lines, environ, phrase in (
            # A folder saved with the cache off, then edited by hand in the file
            # itself: the settings are still off, and --check says which is which.
            ("hand-edited above the settings", "on", ambient, "'/cache/hand-edit'"),
            # A folder from before these settings existed, with an exported budget
            # that its own file never hears about.
            (
                "older file, budget exported only",
                "none",
                {pc.MM_CACHE_SIZE_KEY: "128"},
                "predates these settings entirely",
            ),
            # A file that computes the value: reported as unverifiable, not guessed.
            ("computed by the file", "computed", {}, "cannot say what that launch"),
        ):
            with self.subTest(case=label):
                plan = self.container_plan(values, environ=environ)
                startup = plan.launch_dir / "config" / "start-flash-next-frspec.sh"
                startup.parent.mkdir(parents=True, exist_ok=True)
                text = shipped.read_text()
                if text_lines == "on":
                    text = text.replace(
                        "PENNY_MM_PREPROCESS_CACHE_DIR=\n",
                        "PENNY_MM_PREPROCESS_CACHE_DIR=/cache/hand-edit\n",
                    ).replace(
                        "PENNY_MM_PREPROCESS_CACHE_SIZE_MB=\n",
                        "PENNY_MM_PREPROCESS_CACHE_SIZE_MB=512\n",
                    )
                    environ = {}  # the settings themselves say nothing
                elif text_lines == "none":
                    text = "\n".join(
                        line
                        for line in text.splitlines()
                        if not line.startswith("PENNY_MM_PREPROCESS_CACHE")
                    )
                else:
                    text = text.replace(
                        "PENNY_MM_PREPROCESS_CACHE_DIR=\n",
                        'PENNY_MM_PREPROCESS_CACHE_DIR="$(umask; echo /cache/x)"\n',
                    )
                startup.write_text(text + "\n")
                plan = self.container_plan(values, environ=environ)
                self.assertEqual(plan.errors, [])
                warnings = self.messages(plan, "warn")
                self.assertIn(str(startup), warnings)
                self.assertIn(phrase, warnings)
        # Agreeing on the same pair says nothing: a fresh save writes the file from
        # these settings, and the check has no reason to mention it.
        plan = self.container_plan(
            {
                **values,
                pc.MM_CACHE_DIR_KEY: "/cache/agree",
                pc.MM_CACHE_SIZE_KEY: "256",
            }
        )
        startup = plan.launch_dir / "config" / "start-flash-next-frspec.sh"
        startup.parent.mkdir(parents=True, exist_ok=True)
        text = (
            ROOT / pc.LAUNCH_RELPATH / "config" / "start-flash-next-frspec.sh"
        ).read_text()
        startup.write_text(
            text.replace(
                "PENNY_MM_PREPROCESS_CACHE_DIR=\n",
                "PENNY_MM_PREPROCESS_CACHE_DIR=/cache/agree\n",
            ).replace(
                "PENNY_MM_PREPROCESS_CACHE_SIZE_MB=\n",
                "PENNY_MM_PREPROCESS_CACHE_SIZE_MB=256\n",
            )
            + "\n"
        )
        plan = self.container_plan(
            {
                **values,
                pc.MM_CACHE_DIR_KEY: "/cache/agree",
                pc.MM_CACHE_SIZE_KEY: "256",
            }
        )
        self.assertEqual(plan.errors, [])
        self.assertNotIn("image preprocessing cache", self.messages(plan, "warn"))

    def test_an_ambient_value_the_file_overrides_cannot_break_the_launch(self):
        # The pair the check reads is the pair the launch gets: a saved line (or a
        # saved blank) answers for the key, so what the shell happens to carry about
        # it cannot raise a refusal for a value nothing uses. Root reproduced this in
        # both modes, with a relative directory and a junk budget on the ambient side.
        for ambient in (
            {pc.MM_CACHE_DIR_KEY: "relative/oops"},
            {pc.MM_CACHE_SIZE_KEY: "oops"},
            {
                pc.MM_CACHE_DIR_KEY: " /dev/shm/from-the-shell ",
                pc.MM_CACHE_SIZE_KEY: " 128 ",
            },
            {pc.MM_CACHE_SIZE_KEY: "-3"},
        ):
            with self.subTest(saved="a pair", ambient=ambient):
                plan = self.native_plan(
                    {
                        **self.native_env(),
                        pc.MM_CACHE_DIR_KEY: "/cache/valid",
                        pc.MM_CACHE_SIZE_KEY: "64",
                    },
                    environ=ambient,
                )
                self.assertEqual([i.message for i in plan.errors], [])
                self.assertEqual(plan.env[pc.MM_CACHE_DIR_KEY], "/cache/valid")
                self.assertEqual(plan.env[pc.MM_CACHE_SIZE_KEY], "64")
            with self.subTest(saved="both blank", ambient=ambient):
                plan = self.native_plan(
                    {
                        **self.native_env(),
                        pc.MM_CACHE_DIR_KEY: "",
                        pc.MM_CACHE_SIZE_KEY: "",
                    },
                    environ=ambient,
                )
                self.assertEqual([i.message for i in plan.errors], [])
                self.assertIn("image preprocessing cache: off", "\n".join(plan.summary))
        # An ambient value that *is* the answer is still checked as written, padding
        # included, because the recipe forwards exactly what it is handed.
        plan = self.native_plan(
            self.native_env(),
            environ={
                pc.MM_CACHE_DIR_KEY: " /dev/shm/from-the-shell",
                pc.MM_CACHE_SIZE_KEY: "64",
            },
        )
        self.assertIn(
            "must not have leading or trailing spaces", self.messages(plan, "error")
        )

    def test_a_saved_pair_with_leading_zero_budget_still_launches(self):
        # 001 MiB is the same budget to the plan, to the helper and to the
        # server's own argument parser; refusing it in one of the three is the
        # drift this check exists for.
        plan = self.native_plan(
            {
                **self.native_env(),
                pc.MM_CACHE_DIR_KEY: "/dev/shm/test",
                pc.MM_CACHE_SIZE_KEY: "001",
            }
        )
        self.assertEqual([i.message for i in plan.errors], [])
        self.assertEqual(plan.env[pc.MM_CACHE_SIZE_KEY], "001")
        self.assertIn("with a 001 MiB budget", "\n".join(plan.summary))

    def test_the_container_save_records_the_pair_the_generated_launch_uses(self):
        # An inherited pair used to be frozen into the generated startup script
        # while the settings file said nothing, so a later reload in a clean
        # environment reported a different launch than the one on disk.
        environ = {
            pc.MM_CACHE_DIR_KEY: "/cache/inherited",
            pc.MM_CACHE_SIZE_KEY: "128",
        }
        plan = self.container_plan(self.base_values(), environ=environ)
        self.assertEqual([i.message for i in plan.errors], [])
        startup = self.generated(plan)[
            self.base / "launch out" / "config" / "start-flash-next-frspec.sh"
        ]
        self.assertIn("PENNY_MM_PREPROCESS_CACHE_DIR=/cache/inherited", startup)
        self.assertIn("PENNY_MM_PREPROCESS_CACHE_SIZE_MB=128", startup)
        # The settings a save writes therefore have to carry the pair too; the
        # wizard is the writer, and this is the reload half of that agreement.
        written = pc.serialize_env(
            [
                (
                    "advanced (optional)",
                    [
                        (pc.MM_CACHE_DIR_KEY, plan.env[pc.MM_CACHE_DIR_KEY]),
                        (pc.MM_CACHE_SIZE_KEY, plan.env[pc.MM_CACHE_SIZE_KEY]),
                    ],
                )
            ],
            header=(f"{pc.PROFILE_KEY}=next",),
        )
        settings = self.base / "agreed.env"
        settings.write_text(written)
        reloaded = pc.build_plan(
            "container",
            pc.load_config("container", settings, {}, self.repo),
            {},
            repo_root=self.repo,
        )
        self.assertEqual(reloaded.env[pc.MM_CACHE_DIR_KEY], "/cache/inherited")
        self.assertEqual(reloaded.env[pc.MM_CACHE_SIZE_KEY], "128")
        self.assertIn(
            "image preprocessing cache: shared at /cache/inherited inside the "
            "container with a 128 MiB budget",
            "\n".join(reloaded.summary),
        )

    def test_compose_and_the_environment_examples_carry_the_pair(self):
        compose = (ROOT / pc.COMPOSE_RELPATH).read_text()
        self.assertIn(
            "PENNY_MM_PREPROCESS_CACHE_DIR: ${PENNY_MM_PREPROCESS_CACHE_DIR:-}",
            compose,
        )
        self.assertIn(
            "PENNY_MM_PREPROCESS_CACHE_SIZE_MB: ${PENNY_MM_PREPROCESS_CACHE_SIZE_MB:-}",
            compose,
        )
        # An empty passthrough has to behave like an unset one on the image's own
        # route, or the entrypoint would hand the recipe an empty budget.
        self.assertIn(
            "PENNY_MM_PREPROCESS_CACHE_DIR",
            (ROOT / "docker" / "pennyroyal" / "entrypoint.sh").read_text(),
        )
        for example in (
            ROOT / "configs" / "pennyroyal" / "pennyroyal.env.example",
            ROOT / "docker" / "pennyroyal" / ".env.example",
        ):
            with self.subTest(example=str(example)):
                text = example.read_text()
                self.assertIn(
                    "#PENNY_MM_PREPROCESS_CACHE_DIR=/dev/shm/pennyroyal", text
                )
                self.assertIn("#PENNY_MM_PREPROCESS_CACHE_SIZE_MB=3072", text)


class ContainerLaunchGenerationTests(FixtureMixin):
    """The generated files, and the disk-tier choice that has to agree in both.

    run.sh decides whether /nixl is mounted; the startup script decides whether
    the NIXL storage backend is passed at all. One saved switch drives both, so
    this shares the container fixture and its helpers instead of a second one.
    """

    setUp = ContainerPlanTests.setUp
    container_plan = ContainerPlanTests.container_plan
    base_values = ContainerPlanTests.base_values
    generated = ContainerPlanTests.generated
    regenerate = ContainerPlanTests.regenerate
    run_printed_command = ContainerPlanTests.run_printed_command

    def test_disk_tier_is_on_by_default_in_both_generated_files(self):
        plan = self.container_plan(self.base_values())
        self.assertEqual(plan.env["NIXL"], "on")
        files = self.generated(plan)
        self.assertIn("\nNIXL=on\n", files[self.base / "launch out" / "run.sh"])
        startup = files[
            self.base / "launch out" / "config" / "start-flash-next-frspec.sh"
        ]
        self.assertIn("\nNIXL=on\n", startup)
        # on is the qualified default: the NIXL TOML is written next to it.
        self.assertTrue(
            (self.base / "launch out" / "config" / "nixl-posix-frspec.toml") in files
        )
        self.assertIn("--nixl-root", plan.argv)

    def test_disk_tier_off_aligns_the_mount_and_the_runtime_arguments(self):
        for profile, script in (
            ("next", "start-flash-next-frspec.sh"),
            ("next-plain", "start-flash-next.sh"),
            ("27b", "start-27b-dflash2.sh"),
        ):
            with self.subTest(profile=profile):
                plan = self.container_plan(
                    {
                        **self.base_values(),
                        "LAUNCH_DIR": str(self.base / profile),
                        "NIXL": "off",
                        "HOST_NIXL_STORAGE_BASE": "",
                    },
                    profile=profile,
                )
                # No root is required, so nothing about a missing one is held
                # against the launch, and nothing in it is deleted either.
                self.assertEqual(plan.errors, [])
                self.assertNotIn("NIXL", self.messages(plan, "warn"))
                self.assertIn("--no-nixl", plan.argv)
                self.assertNotIn("--nixl-root", plan.argv)
                self.assertNotIn("--nixl-config", plan.argv)
                files = self.generated(plan)
                run_sh = files[plan.launch_dir / "run.sh"]
                startup = files[plan.launch_dir / "config" / script]
                self.assertIn("\nNIXL=off\n", run_sh)
                self.assertIn("\nNIXL=off\n", startup)
                # The backend config the startup script drops is not shipped
                # either, and the RAM tier line it keeps is untouched.
                self.assertFalse(any(path.name.startswith("nixl-") for path in files))
                self.assertNotIn("SGLANG_HICACHE_NIXL_MAX_CACHE_GB", run_sh)
                self.assertIn("--enable-hierarchical-cache", startup)
                self.assertIn(
                    "GPU radix cache and host-RAM HiCache stay on",
                    "\n".join(plan.summary),
                )
                self.assertEqual(
                    self.run_printed_command(plan)[-3:],
                    ["exec", "bash", f"/config/{script}"],
                )

    def test_disk_tier_off_is_not_an_unlimited_budget(self):
        # A 0 budget means the cache is on with no cap; only NIXL=off removes
        # it, and the summary must never call the two the same thing.
        plan = self.container_plan(
            {
                **self.base_values(),
                "NIXL": "off",
                "SGLANG_HICACHE_NIXL_MAX_CACHE_GB": "0",
            }
        )
        self.assertNotIn("NIXL disk budget", "\n".join(plan.summary))
        plan = self.container_plan(
            {
                **self.base_values(),
                "NIXL": "on",
                "SGLANG_HICACHE_NIXL_MAX_CACHE_GB": "0",
            }
        )
        summary = "\n".join(plan.summary)
        self.assertIn("NIXL disk tier: on", summary)
        self.assertIn("NIXL disk budget: 0 GiB = no cap", summary)

    def test_qualified_27b_knobs_stay_with_their_recipe(self):
        # The 27b recipe pins its capacity, TP and PLE placement in its own
        # launch line, so a saved choice there cannot move the server: the plan
        # refuses it and the generated file keeps the shipped literals instead of
        # pretending the operator's value is in charge.
        plan = self.container_plan(
            {**self.base_values(), "MAX_RUNNING_REQUESTS": "6", "TP_SIZE": "2"},
            profile="27b",
        )
        self.assertIn(
            "is not a setting of the 27b profile", self.messages(plan, "error")
        )
        startup = self.generated(plan)[
            self.base / "launch out" / "config" / "start-27b-dflash2.sh"
        ]
        self.assertNotIn("MAX_RUNNING_REQUESTS=6", startup)
        self.assertIn("\nTP_SIZE=1\n", startup)
        self.assertNotIn("--nvme-ple", plan.argv)
        # On the Next profile the same saved TP is a real setting and is written
        # -- with both cards named, which is what a two-rank file has to say.
        plan = self.container_plan(
            {**self.base_values(), "TP_SIZE": "2", "NVIDIA_GPU": "0,1"}
        )
        self.assertEqual(plan.errors, [])
        startup = self.generated(plan)[
            self.base / "launch out" / "config" / "start-flash-next-frspec.sh"
        ]
        self.assertIn("\nTP_SIZE=2\n", startup)

    def test_a_plain_save_keeps_each_profiles_own_recipe(self):
        # With nothing chosen beyond the required paths, a generated startup
        # file is the shipped recipe with the model paths written out: the
        # profile keeps its own draft, HiCache size, TP and launch line, so a
        # re-save cannot quietly move 27B onto the Next recipe or the reverse.
        for profile, script, wanted in (
            (
                "next",
                "start-flash-next-frspec.sh",
                (
                    "TARGET_MODEL=/models/RadixArk-Qwen3.8-Flash-Next-NVFP4\n",
                    "HICACHE_SIZE_GB=32\n",
                    "--speculative-token-map",
                ),
            ),
            (
                "next-plain",
                "start-flash-next.sh",
                (
                    "TARGET_MODEL=/models/RadixArk-Qwen3.8-Flash-Next-NVFP4\n",
                    "HICACHE_SIZE_GB=32\n",
                    '--speculative-num-steps "$PENNY_MTP_SPEC_STEPS"',
                ),
            ),
            (
                "27b",
                "start-27b-dflash2.sh",
                (
                    "TARGET_MODEL=/models/Qwen3.8-27B-FP8\n",
                    "DRAFT_MODEL=/models/Qwen3.8-27B-DFlash2\n",
                    "HICACHE_SIZE_GB=96\n",
                ),
            ),
        ):
            with self.subTest(profile=profile):
                plan = self.container_plan(self.base_values(), profile=profile)
                self.assertEqual(plan.errors, [])
                files = self.generated(plan)
                startup = files[self.base / "launch out" / "config" / script]
                for line in wanted:
                    self.assertIn(line, startup)
                self.assertIn("\nTP_SIZE=1\n", startup)
                # The accepted adaptive policy is a Next recipe setting: 27B
                # stays on DFlash2 and says nothing about it.
                self.assertEqual("--speculative-adaptive" in startup, profile != "27b")
                # The generated launcher selects the current release, the same
                # one the manual run.sh defaults to.
                self.assertIn(
                    f"IMAGE={pc.DEFAULT_IMAGE}\n",
                    files[self.base / "launch out" / "run.sh"],
                )

    def test_regenerated_next_launches_keep_the_accepted_policy_guard(self):
        # The width policy is selected and hashed by the image's shared selector,
        # not by a literal in the startup file, so a saved launch keeps the guard
        # by keeping the source line and the policy hash it exports. What a save
        # adds is one ordinary settings line naming the choice, in the same block
        # as the capacity and PLE settings it sits beside.
        for profile, script in (
            ("next", "start-flash-next-frspec.sh"),
            ("next-plain", "start-flash-next.sh"),
        ):
            with self.subTest(profile=profile):
                plan = self.container_plan(
                    {**self.base_values(), "PENNY_MTP_POLICY": "adaptive"},
                    profile=profile,
                )
                files = self.generated(plan)
                startup = files[self.base / "launch out" / "config" / script]
                self.assertIn('source "$IMAGE_CONFIGS/mtp-policy.sh"', startup)
                self.assertIn("PENNY_MTP_POLICY=adaptive", startup)
                self.assertIn(
                    '--field "speculative_adaptive_policy_sha256=$ADAPTIVE_SHA"',
                    startup,
                )
                self.assertIn("--speculative-adaptive", startup)
                # Nothing is forwarded to second-guess that line: the settings
                # block is the truth for a generated launch, as it is for every
                # other setting in it, so run.sh grows no special passthrough.
                self.assertNotIn(
                    "PENNY_MTP_POLICY=",
                    files[self.base / "launch out" / "run.sh"],
                )

    def test_a_generated_file_states_the_policy_it_was_given(self):
        # One settings line, resolved the ordinary way: the saved choice wins over
        # an inherited one, and a save that inherited a value records it (that is
        # what makes a saved folder reproduce the launch it was saved from). What
        # was not chosen is not invented: a save with no policy at all writes no
        # line, so the folder keeps the policy the shipped script itself carries
        # and an older image answers for the launch it was qualified with.
        cases = (
            ("adaptive", {"PENNY_MTP_POLICY": "fixed-w4"}, "adaptive", "saved file"),
            (
                None,
                {"PENNY_MTP_POLICY": "adaptive"},
                "adaptive",
                "inherited environment",
            ),
        )
        for saved, environ, expected, origin in cases:
            with self.subTest(saved=saved, environ=environ):
                values = self.base_values()
                if saved:
                    values["PENNY_MTP_POLICY"] = saved
                plan = self.container_plan(values, profile="next", environ=environ)
                self.assertEqual(plan.env["PENNY_MTP_POLICY"], expected)
                self.assertEqual(plan.origins["PENNY_MTP_POLICY"], origin)
                summary = "\n".join(plan.summary)
                self.assertIn(f"MTP width policy: {expected}", summary)
                self.assertIn(f"(from {origin})", summary)
                startup = self.generated(plan)[
                    self.base / "launch out" / "config" / "start-flash-next-frspec.sh"
                ]
                self.assertIn(f"PENNY_MTP_POLICY={expected}", startup)
        # A startup script without the setting (the DFlash2 pair) gets no line,
        # exactly as a pinned knob gets none: the recipe there routes its own width.
        startup = self.generated(
            self.container_plan(
                {**self.base_values(), "PENNY_MTP_POLICY": "fixed-w4"},
                profile="next-dflash2",
            )
        )[self.base / "launch out" / "config" / "start-flash-next-dflash2.sh"]
        self.assertNotIn("PENNY_MTP_POLICY", startup)

    def test_a_container_save_with_no_choice_freezes_no_policy(self):
        # Nothing saved and nothing exported: the settings carry no policy, the
        # generated startup keeps the line it shipped with (untouched, so an older
        # template is not rewritten to a value nobody typed) and the summary says
        # what the recipe answers at the ranks this launch names. The blank that
        # suppresses an inherited value is the same no-choice launch, and TP2 is
        # judged on the ranks the folder froze, not on what a later shell exports.
        # The preview says only 'recipe default' and which way it points: an image
        # predating the topology resolution (v3.2.2 and older) answers the same
        # blank with the tiered and its own capacity pair, so no capacity numbers,
        # policy file or launch flags are claimed here.
        def shipped_text(profile: str) -> str:
            return (
                ROOT / pc.LAUNCH_RELPATH / "config" / pc.STARTUP_BY_PROFILE[profile]
            ).read_text()

        def shipped_line(text: str, lhs: str) -> str:
            return next(
                line for line in text.splitlines() if line.startswith(f"{lhs}=")
            )

        for values, environ, profile, expected, note in (
            (
                {},
                {},
                "next",
                "3.3 single-GPU FR-Spec uses fixed-w4; older images use tiered",
                "(unset:",
            ),
            (
                {"PENNY_MTP_POLICY": ""},
                {"PENNY_MTP_POLICY": "adaptive"},
                "next",
                "3.3 single-GPU FR-Spec uses fixed-w4; older images use tiered",
                "(saved blank:",
            ),
            ({"TP_SIZE": "2", "NVIDIA_GPU": "0,1"}, {}, "next", "tiered", "(unset:"),
            ({}, {}, "next-plain", "tiered", "(unset:"),
        ):
            with self.subTest(profile=profile, **values, environ=environ):
                plan = self.container_plan(
                    {**self.base_values(), **values}, profile=profile, environ=environ
                )
                self.assertEqual(plan.errors, [])
                self.assertEqual(plan.env.get("PENNY_MTP_POLICY", ""), "")
                startup = self.generated(plan)[
                    self.base / "launch out" / "config" / pc.STARTUP_BY_PROFILE[profile]
                ]
                # Neither the policy nor the two capacities it travels with are
                # written down: what the shipped file says is what launches.
                text = shipped_text(profile)
                for lhs in (
                    "PENNY_MTP_POLICY",
                    "MAX_RUNNING_REQUESTS",
                    "MAX_MAMBA_CACHE_SIZE",
                ):
                    try:
                        expected_line = shipped_line(text, lhs)
                    except StopIteration:
                        self.fail(f"shipped {profile} startup carries no {lhs} line")
                    self.assertIn(f"{expected_line}\n", startup)
                summary = "\n".join(plan.summary)
                line = [line for line in plan.summary if "MTP width policy" in line][0]
                self.assertIn(
                    f"MTP width policy: recipe default {note} {expected})", line
                )
                # An implicit answer claims no capacity pair, no policy file and
                # no launch flag: the reviewer's v3.2.2 case reads this line as
                # 'the recipe decides', never as fixed-w4 at 7/36.
                self.assertNotIn("--speculative", line)
                self.assertNotIn("requests", line)
                self.assertNotIn("slots", line)
                self.assertNotIn("adaptive-next", line)

    def test_a_saved_image_pin_survives_regeneration(self):
        # An operator who pinned a release keeps it: re-saving preserves the
        # explicit choice instead of quietly moving the launch, and the new
        # default appears as soon as the pin line is gone. Only preservation is
        # checked here: that older image still needs the setup files that
        # belong to it, as the setup guide says.
        pinned = "ghcr.io/jpezzulli/sglang-rtxpro6000:v3.0.1"
        plan = self.container_plan({**self.base_values(), "PENNYROYAL_IMAGE": pinned})
        self.assertEqual(plan.env["PENNYROYAL_IMAGE"], pinned)
        self.assertIn(
            f"IMAGE={pinned}\n",
            self.generated(plan)[self.base / "launch out" / "run.sh"],
        )
        self.assertEqual(plan.argv[plan.argv.index("--image") + 1], pinned)
        # Same saved settings, no pin line: the current default is selected.
        plan = self.container_plan(self.base_values())
        self.assertIn(
            f"IMAGE={pc.DEFAULT_IMAGE}\n",
            self.generated(plan)[self.base / "launch out" / "run.sh"],
        )
        self.assertEqual(plan.argv[plan.argv.index("--image") + 1], pc.DEFAULT_IMAGE)

    def test_nvme_ple_keeps_its_own_independent_choice(self):
        (self.base / "ple snapshot").mkdir()
        plan = self.container_plan(
            {
                **self.base_values(),
                "NIXL": "off",
                "PENNY_PLE_BACKEND": "nvme",
                "PENNY_PLE_NVME_MODEL": str(self.base / "ple snapshot"),
            }
        )
        self.assertIn("--nvme-ple", plan.argv)
        run_sh = self.generated(plan)[self.base / "launch out" / "run.sh"]
        self.assertIn("\nNVME_PLE=on\n", run_sh)
        self.assertIn("\nNIXL=off\n", run_sh)
        # io_uring stays permitted for the PLE reader without the disk tier.
        self.assertIn("seccomp=unconfined", " ".join(self.run_printed_command(plan)))

    def test_host_paths_with_spaces_and_dollars_survive_generation(self):
        odd = self.base / "share $models [v1]"
        odd.mkdir()
        (odd / "RadixArk-Qwen3.8-Flash-Next-NVFP4").mkdir()
        values = {**self.base_values(), "HOST_MODELS_ROOT": str(odd)}
        plan = self.container_plan(values)
        self.assertEqual(plan.errors, [])
        run_sh = self.generated(plan)[self.base / "launch out" / "run.sh"]
        self.assertIn(f"HOST_MODELS_ROOT={shlex.quote(str(odd))}", run_sh)
        argv = self.run_printed_command(plan)
        self.assertIn(f"{odd}:/models:ro", argv)

    def test_a_broken_template_is_named_and_never_guessed(self):
        empty = self.base / "no-templates"
        (empty / "configs" / "pennyroyal").mkdir(parents=True)
        config = pc.load_config("container", self.env_file, {}, self.repo)
        plan = pc.build_plan("container", config, {}, repo_root=empty)
        self.assertIn("launch template is missing", self.messages(plan, "error"))
        with self.assertRaises(pc.ConfigError):
            pc.container_launch_files(plan)

    def test_saved_forward_unknown_tools_reaches_the_container(self):
        # A saved false must arrive as false in the launched process, not be
        # rewritten to the script's qualified default on the way.
        plan = self.container_plan(
            {**self.base_values(), "SGLANG_FORWARD_UNKNOWN_TOOLS": "false"},
            environ={"SGLANG_FORWARD_UNKNOWN_TOOLS": "true"},
        )
        self.assertEqual(plan.env["SGLANG_FORWARD_UNKNOWN_TOOLS"], "false")
        run_sh = self.generated(plan)[self.base / "launch out" / "run.sh"]
        self.assertIn("  -e SGLANG_FORWARD_UNKNOWN_TOOLS=false", run_sh)
        startup = self.generated(plan)[
            self.base / "launch out" / "config" / "start-flash-next-frspec.sh"
        ]
        # The mounted script keeps the value it was handed instead of exporting
        # its own literal over it.
        self.assertIn(
            "export SGLANG_FORWARD_UNKNOWN_TOOLS="
            '"${SGLANG_FORWARD_UNKNOWN_TOOLS:-true}"',
            startup,
        )
        self.assertNotIn("export SGLANG_FORWARD_UNKNOWN_TOOLS=true\n", startup)
        argv = self.run_printed_command(plan)
        # docker is handed the saved value as its own -e argument.
        self.assertIn("-e", argv)
        self.assertIn("SGLANG_FORWARD_UNKNOWN_TOOLS=false", argv)
        self.assertNotIn("SGLANG_FORWARD_UNKNOWN_TOOLS=true", argv)

    def test_unsupported_27b_settings_are_refused_not_ignored(self):
        # The 27b recipe pins 4/24, TP1 and RAM PLE in its own launch line, so a
        # saved choice there would be forwarded and then quietly dropped. Its KV
        # cap is the opposite case: unset means automatic sizing and a saved cap
        # reaches the server, so MAX_TOTAL_TOKENS is not refused any more.
        for name, value in (
            ("MAX_RUNNING_REQUESTS", "8"),
            ("MAX_MAMBA_CACHE_SIZE", "48"),
            ("TP_SIZE", "2"),
            ("PENNY_PLE_BACKEND", "nvme"),
        ):
            with self.subTest(name=name):
                plan = self.container_plan(
                    {**self.base_values(), name: value}, profile="27b"
                )
                messages = self.messages(plan, "error")
                self.assertIn(f"{name}={value}", messages)
                self.assertIn("is not a setting of the 27b profile", messages)
                # Every key here has a literal in the recipe, so the operator
                # learns what actually runs.
                self.assertIn("launches with", messages)

    def test_27b_honours_an_explicit_kv_cap(self):
        # Auto sizing is the default; a deliberate cap survives to the launch.
        plan = self.container_plan(
            {**self.base_values(), "MAX_TOTAL_TOKENS": "262144"}, profile="27b"
        )
        self.assertEqual(plan.errors, [])
        run_sh = self.generated(plan)[self.base / "launch out" / "run.sh"]
        self.assertIn("  -e MAX_TOTAL_TOKENS=262144", run_sh)

    def test_27b_accepts_what_its_recipe_actually_uses(self):
        # Compatible saved values (the profile's own numbers) and an unset key
        # stay silent: nothing here invents 27b tuning or blocks an older file.
        plan = self.container_plan(
            {
                **self.base_values(),
                "MAX_RUNNING_REQUESTS": "4",
                "MAX_MAMBA_CACHE_SIZE": "24",
                "TP_SIZE": "1",
            },
            profile="27b",
        )
        self.assertEqual(plan.errors, [])
        plan = self.container_plan(self.base_values(), profile="27b")
        self.assertEqual(plan.errors, [])
        # The Next profiles read every one of these, so they stay available.
        plan = self.container_plan(
            {
                **self.base_values(),
                "MAX_RUNNING_REQUESTS": "8",
                "MAX_MAMBA_CACHE_SIZE": "48",
                "MAX_TOTAL_TOKENS": "262144",
                "TP_SIZE": "2",
                "NVIDIA_GPU": "0,1",
            }
        )
        self.assertEqual(plan.errors, [])
        startup = self.generated(plan)[
            self.base / "launch out" / "config" / "start-flash-next-frspec.sh"
        ]
        self.assertIn("\nMAX_RUNNING_REQUESTS=8\n", startup)
        self.assertIn("\nTP_SIZE=2\n", startup)
        run_sh = self.generated(plan)[self.base / "launch out" / "run.sh"]
        self.assertIn("  -e MAX_TOTAL_TOKENS=262144", run_sh)

    def test_nvme_ple_snapshot_is_checked_like_a_model_path(self):
        # The snapshot is read inside the container, so an arbitrary host
        # directory has to fail here and not at the first cache miss.
        plan = self.container_plan(
            {
                **self.base_values(),
                "PENNY_PLE_BACKEND": "nvme",
                "PENNY_PLE_NVME_MODEL": "/srv/elsewhere/ple",
            }
        )
        self.assertIn(
            "PENNY_PLE_NVME_MODEL must live under /models/",
            self.messages(plan, "error"),
        )
        plan = self.container_plan(
            {
                **self.base_values(),
                "PENNY_PLE_BACKEND": "nvme",
                "PENNY_PLE_NVME_MODEL": "/models/not-prepared",
            }
        )
        self.assertIn(
            "does not exist under the models mount", self.messages(plan, "error")
        )
        plan = self.container_plan({**self.base_values(), "PENNY_PLE_BACKEND": "nvme"})
        self.assertIn(
            "PENNY_PLE_BACKEND=nvme needs PENNY_PLE_NVME_MODEL",
            self.messages(plan, "error"),
        )
        prepared = self.host_root / "flash-next-ple"
        prepared.mkdir(exist_ok=True)
        plan = self.container_plan(
            {
                **self.base_values(),
                "PENNY_PLE_BACKEND": "nvme",
                "PENNY_PLE_NVME_MODEL": "/models/flash-next-ple",
            }
        )
        self.assertEqual(plan.errors, [])
        self.assertIn("--nvme-ple", plan.argv)
        run_sh = self.generated(plan)[self.base / "launch out" / "run.sh"]
        self.assertIn("\nNVME_PLE=on\n", run_sh)
        self.assertIn("  -e PENNY_PLE_NVME_MODEL=/models/flash-next-ple", run_sh)

    def test_nvme_ple_stays_independent_of_the_disk_tier(self):
        # Turning the disk tier off must not ask for a NIXL root the PLE reader
        # never uses, and must not drop the io_uring permission it does need.
        (self.host_root / "flash-next-ple").mkdir(exist_ok=True)
        plan = self.container_plan(
            {
                **self.base_values(),
                "NIXL": "off",
                "HOST_NIXL_STORAGE_BASE": "",
                "PENNY_PLE_BACKEND": "nvme",
                "PENNY_PLE_NVME_MODEL": "/models/flash-next-ple",
            }
        )
        self.assertEqual(plan.errors, [])
        self.assertIn("--no-nixl", plan.argv)
        self.assertIn("--nvme-ple", plan.argv)
        files = self.generated(plan)
        run_sh = files[self.base / "launch out" / "run.sh"]
        self.assertIn("  -e PENNY_PLE_NVME_MODEL=/models/flash-next-ple", run_sh)
        self.assertFalse(any(path.name.startswith("nixl-") for path in files))

    # --- generated launch files are written as one set -------------------------

    def test_generated_launch_keeps_every_knob_the_compose_path_forwards(self):
        # The manual compose file is the existing contract for what a container
        # may be told. Anything it forwards has to arrive by one of the two
        # generated routes, or the beta path silently loses a supported setting.
        compose = (ROOT / pc.COMPOSE_RELPATH).read_text()
        block = compose.split("environment:", 1)[1].split("volumes:", 1)[0]
        forwarded = [
            line.split(":")[0].strip()
            for line in block.splitlines()
            if line.strip() and not line.strip().startswith("#") and ":" in line
        ]
        # Settings the startup script states in its own block instead.
        owned_by_script = {
            "TARGET_MODEL",
            "DRAFT_MODEL",
            "CACHE_BASE",
            "NIXL_STORAGE_BASE",
            "PENNY_HICACHE_SIZE_GB",
            "PENNY_PLE_BACKEND",
            "SGLANG_MM_PREPROCESS_DEVICE",
            "TP_SIZE",
            "MAX_RUNNING_REQUESTS",
            "MAX_MAMBA_CACHE_SIZE",
            pc.PROFILE_KEY.upper(),
            # run.sh names this one in its own docker arguments, as the value the
            # caller exported rather than a saved literal, and the startup file
            # states it as the default of that same expansion.
            pc.MTP_POLICY_KEY,
            # run.sh forwards the caller's PYTORCH_CUDA_ALLOC_CONF into the
            # container under this private handoff name, which only the shipped
            # NEXTN startup files resolve; like the policy it is carried by the
            # template, not a saved or passthrough key.
            "PENNYROYAL_LAUNCH_CUDA_ALLOC_CONF",
            # The serving alias (#169) is likewise carried by the shipped
            # template: run.sh forwards a nonempty export as one quoted -e under
            # its own name and the maintained NEXTN startup files expand it, so
            # it is template-forwarded rather than saved or passthrough.
            "SERVED_MODEL_NAME",
            # The image preprocessing cache pair is a setting of the startup file
            # itself, on the line the save writes, exactly like the capacity
            # knobs; only the Compose path takes it from the environment.
            pc.MM_CACHE_DIR_KEY,
            pc.MM_CACHE_SIZE_KEY,
        }
        missing = [
            name
            for name in forwarded
            if name not in owned_by_script and name not in pc.CONTAINER_PASSTHROUGH_KEYS
        ]
        self.assertEqual(missing, [], f"dropped knobs: {missing}")

        # And those that are neither managed keys nor script settings still
        # reach the container as a saved or inherited value would.
        plan = self.container_plan(
            {
                **self.base_values(),
                "PENNY_REASONING_EFFORT": "high",
                "NCCL_P2P_DISABLE": "1",
                # The accepted private GDN override: not a wizard question, and
                # the startup file only names it as a default it honours, so the
                # saved value has to be forwarded or the opt-out disappears.
                "FLASHINFER_GDN_FP16_ACCUM_MMA": "0",
            },
            environ={"PENNY_REASONING_EFFORT": "low"},
        )
        self.assertEqual(plan.env["PENNY_REASONING_EFFORT"], "high")
        run_sh = self.generated(plan)[self.base / "launch out" / "run.sh"]
        self.assertIn("  -e PENNY_REASONING_EFFORT=high", run_sh)
        self.assertIn("  -e NCCL_P2P_DISABLE=1", run_sh)
        self.assertIn("  -e FLASHINFER_GDN_FP16_ACCUM_MMA=0", run_sh)
        # The allocator override reaches the container under the private handoff
        # name carried by the shipped template, so run.sh forwards the caller's
        # PYTORCH_CUDA_ALLOC_CONF without leaking that variable to other profiles.
        self.assertIn(
            'docker_args+=(-e "PENNYROYAL_LAUNCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF")',
            run_sh,
        )
        argv = self.run_printed_command(plan)
        self.assertIn("PENNY_REASONING_EFFORT=high", argv)
        self.assertIn("NCCL_P2P_DISABLE=1", argv)
        self.assertIn("FLASHINFER_GDN_FP16_ACCUM_MMA=0", argv)

        # Inherited works the same way when nothing was saved, and a saved value
        # still beats the caller's shell.
        inherited = self.container_plan(
            self.base_values(),
            environ={"FLASHINFER_GDN_FP16_ACCUM_MMA": "0"},
        )
        self.assertEqual(inherited.env["FLASHINFER_GDN_FP16_ACCUM_MMA"], "0")
        self.assertIn(
            "  -e FLASHINFER_GDN_FP16_ACCUM_MMA=0",
            self.generated(inherited)[self.base / "launch out" / "run.sh"],
        )
        saved_wins = self.container_plan(
            {**self.base_values(), "FLASHINFER_GDN_FP16_ACCUM_MMA": "0"},
            environ={"FLASHINFER_GDN_FP16_ACCUM_MMA": "1"},
        )
        self.assertEqual(saved_wins.env["FLASHINFER_GDN_FP16_ACCUM_MMA"], "0")

        # Neither saved nor inherited: the launch names nothing, so the Next
        # startup file's own default of 1 stays in charge.
        untouched = self.container_plan(self.base_values())
        self.assertNotIn("FLASHINFER_GDN_FP16_ACCUM_MMA", untouched.env)
        self.assertNotIn(
            "FLASHINFER_GDN_FP16_ACCUM_MMA",
            self.generated(untouched)[self.base / "launch out" / "run.sh"],
        )

    def test_a_saved_blank_opt_in_is_a_choice_and_not_a_hole(self):
        # 3.2.0-tp2-test wiring, 3.2.1 defaults: an explicit blank
        # PENNY_MOE_RUNNER_BACKEND is the saved answer "keep the default", i.e. the
        # SM12x runner and the wide levers on at TP2, the untouched launch anywhere
        # else. Forwarding only nonempty values would drop that
        # pair and let the caller's exported candidate in through the hole, so the
        # generated launch carries the empty -e pair (the image entrypoint already
        # reads an empty passthrough as unset) and run.sh leaves a name the array
        # already carries alone.
        plan = self.container_plan(
            {**self.base_values(), "PENNY_MOE_RUNNER_BACKEND": ""},
            environ={"PENNY_MOE_RUNNER_BACKEND": "flashinfer_sm12x_nvfp4"},
        )
        self.assertEqual(plan.errors, [])
        self.assertEqual(plan.env["PENNY_MOE_RUNNER_BACKEND"], "")
        run_sh = self.generated(plan)[self.base / "launch out" / "run.sh"]
        self.assertIn("  -e PENNY_MOE_RUNNER_BACKEND=", run_sh)
        # Unset names are still not forwarded at all, and an opt-in with a real
        # saved value keeps travelling as that value.
        self.assertNotIn("  -e QWEN_EP_HC_WIDE", run_sh)
        chosen = self.container_plan(
            {**self.base_values(), "QWEN_EP_HC_WIDE": "1"}, environ={}
        )
        self.assertIn(
            "  -e QWEN_EP_HC_WIDE=1",
            self.generated(chosen)[self.base / "launch out" / "run.sh"],
        )
        # The other passthrough keys keep their old rule: a saved blank there is an
        # absent setting, so nothing is forwarded and the recipe default stands.
        blank_other = self.container_plan(
            {**self.base_values(), "PENNY_REASONING_EFFORT": ""}, environ={}
        )
        self.assertEqual(blank_other.env.get("PENNY_REASONING_EFFORT"), "")
        self.assertNotIn(
            "  -e PENNY_REASONING_EFFORT",
            self.generated(blank_other)[self.base / "launch out" / "run.sh"],
        )

    def test_an_existing_folder_is_inspected_as_it_was_generated(self):
        # A generated folder publishes what its own run.sh forwards, so --check on
        # an existing folder reads those two lines and nothing else: a folder made
        # with Live off stays off however the shell looks today, and a folder made
        # with the pair stays configured even after the export is gone.
        url = "wss://grafana.example.org/api/live/push/pennyroyal"
        # The shlex form is the one the launcher writes, not a shell word.
        token_file = "/run/secrets/grafana-live token"
        values = self.base_values()
        off = self.regenerate(values)
        reloaded = self.container_plan(values, environ={pc.GRAFANA_LIVE_URL_KEY: url})
        self.assertEqual(reloaded.env[pc.GRAFANA_LIVE_URL_KEY], "")
        self.assertIn("Grafana Live: off", "\n".join(reloaded.summary))
        shutil.rmtree(off.launch_dir, ignore_errors=True)

        with_pair = self.regenerate(
            {
                **values,
                pc.GRAFANA_LIVE_URL_KEY: url,
                pc.GRAFANA_LIVE_TOKEN_FILE_KEY: token_file,
            }
        )
        run_sh = dict(pc.container_launch_files(with_pair))[
            with_pair.launch_dir / "run.sh"
        ]
        self.assertIn("  -e PENNY_GRAFANA_LIVE_URL=" + url, run_sh)
        self.assertIn(
            "  -e 'PENNY_GRAFANA_LIVE_TOKEN_FILE=/run/secrets/grafana-live token'",
            run_sh,
        )
        again = self.container_plan(values)
        self.assertEqual(again.env[pc.GRAFANA_LIVE_URL_KEY], url)
        self.assertEqual(again.env[pc.GRAFANA_LIVE_TOKEN_FILE_KEY], token_file)
        self.assertEqual(
            again.origins[pc.GRAFANA_LIVE_URL_KEY], "generated launch files"
        )
        self.assertIn("Grafana Live: configured", "\n".join(again.summary))
        # A new save is still judged on its own answers, not on the folder it is
        # about to leave behind: the same settings name no destination here, while
        # the check of the folder that exists above reports the pair frozen in it.
        proposal = self.container_plan(values, adopt_generated=False)
        self.assertNotIn(pc.GRAFANA_LIVE_URL_KEY, proposal.env)
        self.assertIn("Grafana Live: off", "\n".join(proposal.summary))
        shutil.rmtree(with_pair.launch_dir, ignore_errors=True)

    def test_the_live_pair_reaches_the_generated_launch_and_compose_too(self):
        # The container route is the same pass-through with one more hop: run.sh
        # has to name both values, because nothing reads the settings file when
        # the container starts. The secret is not one of them -- the file is
        # mounted by the operator's own override, so this file grows no mount,
        # no service and no port for it.
        pair = {
            pc.GRAFANA_LIVE_URL_KEY: (
                "wss://grafana.example.org/api/live/push/pennyroyal"
            ),
            pc.GRAFANA_LIVE_TOKEN_FILE_KEY: "/run/secrets/grafana-live.token",
        }
        files = self.generated(self.container_plan({**self.base_values(), **pair}))
        run_sh = files[self.base / "launch out" / "run.sh"]
        self.assertIn(
            f"  -e {pc.GRAFANA_LIVE_URL_KEY}={pair[pc.GRAFANA_LIVE_URL_KEY]}", run_sh
        )
        self.assertIn(
            "  -e PENNY_GRAFANA_LIVE_TOKEN_FILE=/run/secrets/grafana-live.token", run_sh
        )
        # The mounted startup script never names the pair (the frontend reads it
        # out of the container environment), so the file an operator edits is the
        # file that shipped.
        startup = files[
            self.base / "launch out" / "config" / "start-flash-next-frspec.sh"
        ]
        self.assertNotIn("GRAFANA_LIVE", startup)
        # An ordinary save writes no Grafana-shaped argument at all.
        plain = self.generated(self.container_plan(self.base_values()))[
            self.base / "launch out" / "run.sh"
        ]
        self.assertNotIn("GRAFANA_LIVE", plain)
        # The manual Compose route forwards both names, empty by default, and the
        # native example file documents the pair commented out.
        compose = (ROOT / pc.COMPOSE_RELPATH).read_text()
        for name in pc.GRAFANA_LIVE_KEYS:
            self.assertIn(f"{name}: ${{{name}:-}}", compose)
        example = (
            ROOT / "configs" / "pennyroyal" / "pennyroyal.env.example"
        ).read_text()
        self.assertIn("#PENNY_GRAFANA_LIVE_URL=wss://", example)
        self.assertIn("#PENNY_GRAFANA_LIVE_TOKEN_FILE=/etc/", example)
        self.assertIn("configs/pennyroyal/GRAFANA-LIVE.md", example)

    def test_a_saved_key_nothing_reads_is_named_not_promise(self):
        # plan.env carries unknown keys for the native launcher; in the
        # container they cannot silently become part of the launch.
        plan = self.container_plan({**self.base_values(), "MY_OWN_KNOB": "yes"})
        self.assertEqual(plan.errors, [])
        self.assertIn(
            "MY_OWN_KNOB=yes is saved but no Pennyroyal container "
            "launch file reads it",
            self.messages(plan, "warn"),
        )

    def test_the_nixl_toml_is_only_required_while_the_tier_is_mounted(self):
        # A checkout without the profile's NIXL TOML still plans an off launch:
        # nothing in that path reads the file, so it must not be demanded.
        empty = self.base / "partial-templates"
        (empty / "docker" / "pennyroyal" / "launch" / "config").mkdir(parents=True)
        for relative in ("run.sh", "config/start-flash-next.sh"):
            source = ROOT / pc.LAUNCH_RELPATH / relative
            target = empty / "docker" / "pennyroyal" / "launch" / relative
            target.write_text(source.read_text())
        values = {**self.base_values(), "NIXL": "off", "HOST_NIXL_STORAGE_BASE": ""}
        path = self.base / "partial.env"
        path.write_text(
            pc.serialize_env(
                [("", sorted(values.items()))], header=(f"{pc.PROFILE_KEY}=next-plain",)
            )
        )
        config = pc.load_config("container", path, {}, empty)
        plan = pc.build_plan("container", config, {}, repo_root=empty)
        self.assertEqual([issue.message for issue in plan.errors], [])
        self.assertIn(
            "\nNIXL=off\n",
            dict(pc.container_launch_files(plan))[plan.launch_dir / "run.sh"],
        )
        values["NIXL"] = "on"
        path.write_text(
            pc.serialize_env(
                [("", sorted(values.items()))], header=(f"{pc.PROFILE_KEY}=next-plain",)
            )
        )
        on_plan = pc.build_plan(
            "container",
            pc.load_config("container", path, {}, empty),
            {},
            repo_root=empty,
        )
        self.assertIn("launch template is missing", self.messages(on_plan, "error"))


class NativeDiskTierPlanTests(FixtureMixin):
    """The same on/off choice on the native path: the recipe decides nothing
    about the disk tier by itself when the saved settings say otherwise."""

    def test_disk_tier_is_on_by_default(self):
        plan = self.native_plan(self.native_env())
        self.assertEqual(plan.env["NIXL"], "on")
        self.assertIn("NIXL disk tier: on", "\n".join(plan.summary))
        self.assertIn("NIXL disk budget: 0 GiB = no cap", "\n".join(plan.summary))

    def test_off_needs_no_nixl_root_and_keeps_everything_else(self):
        plan = self.native_plan(
            {**self.native_env(), "NIXL": "off", "NIXL_STORAGE_BASE": ""}
        )
        self.assertEqual(plan.errors, [])
        self.assertEqual(plan.env["NIXL"], "off")
        summary = "\n".join(plan.summary)
        self.assertIn("NIXL disk tier: off", summary)
        self.assertNotIn("NIXL disk budget", summary)
        # The RAM tier and the recipe choice are untouched by the switch.
        self.assertIn("RAM cache (HiCache): 32 GB as --hicache-size", summary)
        self.assertEqual(Path(plan.argv[0]).name, "serve-flash-next-frspec.sh")

    def test_off_does_not_report_a_missing_nixl_root(self):
        blocker = self.base / "nixl blocker"
        blocker.write_text("x")
        plan = self.native_plan(
            {**self.native_env(), "NIXL": "off", "NIXL_STORAGE_BASE": str(blocker)}
        )
        self.assertEqual(self.messages(plan, "error"), "")
        plan = self.native_plan(
            {**self.native_env(), "NIXL": "on", "NIXL_STORAGE_BASE": str(blocker)}
        )
        self.assertIn("not-a-directory", self.messages(plan, "error"))

    def test_gpu_index_and_capacity_still_reach_the_recipe(self):
        plan = self.native_plan(
            {**self.native_env(), "NIXL": "off", "TP_SIZE": "2", "GPU": "1"}
        )
        self.assertEqual(plan.env["TP_SIZE"], "2")
        self.assertEqual(plan.env["CUDA_VISIBLE_DEVICES"], "1")

    # --- WSL2 host-memory workaround (SGLANG_HICACHE_TORCH_PINNED_ALLOC) -----

    def test_compose_file_carries_the_wsl2_pinned_alloc_with_an_off_default(self):
        text = (ROOT / pc.COMPOSE_RELPATH).read_text()
        self.assertIn(
            "SGLANG_HICACHE_TORCH_PINNED_ALLOC: "
            "${SGLANG_HICACHE_TORCH_PINNED_ALLOC:-false}",
            text,
        )
        self.assertIn(
            "#SGLANG_HICACHE_TORCH_PINNED_ALLOC=false",
            (ROOT / "docker/pennyroyal/.env.example").read_text(),
        )


class NewSaveTests(unittest.TestCase):
    """An explicit save creates NEW outputs or nothing; it never replaces."""

    def test_saved_names_are_timestamped_and_never_reused(self):
        import tempfile

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            stamp = "20261006T072130"
            config = root / "pennyroyal.env"
            first = pc.timestamped_new_path(config, stamp)
            self.assertEqual(first, root / "pennyroyal-20261006T072130.env")
            first.write_text("A=1\n")
            # A second save inside one second must not point at the file the
            # first one just wrote.
            self.assertEqual(
                pc.timestamped_new_path(config, stamp),
                root / "pennyroyal-20261006T072130-2.env",
            )
            launch = root / "pennyroyal-container"
            new_dir = pc.timestamped_new_path(launch, stamp, directory=True)
            self.assertEqual(new_dir, root / "pennyroyal-container-20261006T072130")
            new_dir.mkdir()
            self.assertEqual(
                pc.timestamped_new_path(launch, stamp, directory=True),
                root / "pennyroyal-container-20261006T072130-2",
            )

    def test_repeat_saves_on_generated_paths_keep_one_timestamp_suffix(self):
        # Review regression: rerunning against the file just saved (and its
        # saved LAUNCH_DIR) used to stack timestamps until ENAMETOOLONG. The
        # previous generated suffix is replaced, not appended to, so names
        # stay bounded and readable, every set is still unique, and the
        # operator's original input file never changes.
        import tempfile

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "pennyroyal.env"
            source.write_text("A=input\n")
            current_settings, current_dir = source, root / "pennyroyal-container"
            names, dir_names = [], []
            for number in range(15):
                stamp = f"2026100{number % 10}T1200{number:02d}"
                nxt = pc.timestamped_new_path(current_settings, stamp)
                new_dir = pc.timestamped_new_path(current_dir, stamp, directory=True)
                pc.create_new_files(
                    [(nxt, f"N={number}\n"), (new_dir / "run.sh", "#!/bin/sh\n")],
                    private=(nxt,),
                )
                names.append(nxt.name)
                dir_names.append(new_dir.name)
                # The next save reads exactly what the previous one wrote.
                current_settings, current_dir = nxt, new_dir
            self.assertEqual(len(set(names)), 15, names)
            self.assertEqual(len(set(dir_names)), 15, dir_names)
            for name in names:
                self.assertRegex(name, r"^pennyroyal-\d{8}T\d{6}(?:-\d+)?\.env$")
                self.assertLess(len(name), 40)
            for name in dir_names:
                self.assertRegex(name, r"^pennyroyal-container-\d{8}T\d{6}(?:-\d+)?$")
                self.assertLess(len(name), 40)
            self.assertEqual(source.read_text(), "A=input\n")
            self.assertFalse(source.stat().st_mode & 0o111)

    def test_created_files_use_the_documented_modes_and_create_parents(self):
        import tempfile

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = root / "pennyroyal.env"
            run_sh = root / "new launch" / "run.sh"
            toml = root / "new launch" / "config" / "nixl-posix.toml"
            pc.create_new_files(
                [
                    (settings, "NIXL=off\n"),
                    (run_sh, "#!/bin/sh\nx\n"),
                    (toml, "a = 1\n"),
                ],
                private=(settings,),
            )
            self.assertEqual(settings.stat().st_mode & 0o777, 0o600)
            self.assertEqual(run_sh.stat().st_mode & 0o777, 0o755)
            self.assertEqual(toml.stat().st_mode & 0o777, 0o644)
            self.assertEqual(pc.read_env_file(settings), {"NIXL": "off"})

    def test_an_existing_destination_is_refused_not_replaced(self):
        # A previous file is the operator's: it is not even opened for
        # writing, and the new set of the refused save disappears completely.
        import tempfile

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            kept = root / "pennyroyal.env"
            kept.write_text("A=1\n")
            kept.chmod(0o640)
            fresh = root / "launch" / "run.sh"
            with self.assertRaises(pc.ConfigError) as caught:
                pc.create_new_files([(fresh, "#!/bin/sh\nnew\n"), (kept, "A=2\n")])
            self.assertIn("refusing to replace", str(caught.exception))
            self.assertEqual(kept.read_text(), "A=1\n")
            self.assertEqual(kept.stat().st_mode & 0o777, 0o640)
            self.assertFalse(fresh.exists())
            self.assertFalse((root / "launch").exists())
            self.assertEqual(sorted(p.name for p in root.iterdir()), ["pennyroyal.env"])

    def test_a_failed_write_removes_only_what_this_save_created(self):
        # ENOSPC on the last fsync: every NEW file of this save goes again
        # (with the folders it created), while an earlier save's file stays
        # byte-for-byte as it was.
        import tempfile

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            earlier = root / "pennyroyal-20261006T072130.env"
            earlier.write_text("A=1\n")
            earlier_bytes = earlier.read_bytes()
            earlier_mode = earlier.stat().st_mode & 0o777
            settings = root / "pennyroyal-20261006T072200.env"
            run_sh = root / "new launch" / "run.sh"
            startup = root / "new launch" / "config" / "start-flash-next.sh"
            real_fsync = pc.os.fsync
            attempts = {"n": 0}

            def no_space_on_the_last_write(fd):
                attempts["n"] += 1
                if attempts["n"] == 3:
                    raise OSError(28, "No space left on device")
                return real_fsync(fd)

            pc.os.fsync = no_space_on_the_last_write
            try:
                with self.assertRaises(pc.ConfigError) as caught:
                    pc.create_new_files(
                        [
                            (settings, "NIXL=off\n"),
                            (run_sh, "#!/bin/sh\nx\n"),
                            (startup, "#!/bin/sh\ny\n"),
                        ],
                        private=(settings,),
                    )
            finally:
                pc.os.fsync = real_fsync
            self.assertIn("No space left on device", str(caught.exception))
            self.assertEqual(earlier.read_bytes(), earlier_bytes)
            self.assertEqual(earlier.stat().st_mode & 0o777, earlier_mode)
            self.assertFalse(settings.exists())
            self.assertFalse((root / "new launch").exists())
            self.assertEqual(
                sorted(p.name for p in root.iterdir()),
                ["pennyroyal-20261006T072130.env"],
            )

    def test_a_parent_blocked_by_a_regular_file_is_a_readable_failure(self):
        # mkdir problems (a regular file where a folder belongs, a denied
        # parent) must read like every other save failure, not escape as raw
        # NotADirectoryError/PermissionError through the wizard, and must
        # still delete only this attempt's own new files.
        import tempfile

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            blocker = root / "not-a-folder"
            blocker.write_text("mine\n")
            settings = root / "pennyroyal.env"
            with self.assertRaises(pc.ConfigError) as caught:
                pc.create_new_files(
                    [(settings, "A=1\n"), (blocker / "launch" / "run.sh", "x\n")],
                    private=(settings,),
                )
            self.assertIn("launch", str(caught.exception))
            self.assertFalse(settings.exists(), "the attempt's new settings are gone")
            self.assertFalse((root / "launch").exists())
            self.assertEqual(blocker.read_text(), "mine\n")
            if os.geteuid() == 0:  # a root shell ignores the permission rows
                self.skipTest("permission bits do not apply to root")
            locked = root / "locked"
            locked.mkdir()
            locked.chmod(0o500)
            try:
                with self.assertRaises(pc.ConfigError) as caught:
                    pc.create_new_files([(locked / "sub" / "run.sh", "x\n")])
            finally:
                locked.chmod(0o700)
            self.assertIn("sub", str(caught.exception))
            self.assertTrue(locked.is_dir())

    def test_the_same_destination_named_twice_is_refused(self):
        import tempfile

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "run.sh"
            with self.assertRaises(pc.ConfigError):
                pc.create_new_files([(path, "a\n"), (path, "b\n")])
            self.assertFalse(path.exists())


class BuildEnvTests(unittest.TestCase):
    def test_helper_exports_the_existing_defaults_and_respects_presets(self):
        helper = SCRIPTS / "build-env.sh"
        script = (
            f'set -euo pipefail\nsource "{helper}"\n'
            "for name in CUDA_HOME CC CXX TORCH_CUDA_ARCH_LIST "
            "PENNY_BUILD_JOBS MAX_JOBS FLASHINFER_NVCC_THREADS "
            "TORCHINDUCTOR_COMPILE_THREADS; do "
            'printf "%s=%s\\n" "$name" "${!name}"; done'
        )
        run = subprocess.run(
            ["bash", "-c", script],
            capture_output=True,
            text=True,
            check=True,
            env={"PATH": "/usr/bin:/bin"},
        )
        values = dict(line.split("=", 1) for line in run.stdout.splitlines())
        self.assertEqual(values["PENNY_BUILD_JOBS"], "4")
        self.assertEqual(values["MAX_JOBS"], "4")
        # The generic default covers the three supported RTX families with
        # PTX kept at 12.0 for JIT on newer chips; it is not SM120-only.
        self.assertEqual(values["TORCH_CUDA_ARCH_LIST"], "8.6 8.9 12.0+PTX")
        self.assertEqual(values["FLASHINFER_NVCC_THREADS"], "1")
        run = subprocess.run(
            ["bash", "-c", script],
            capture_output=True,
            text=True,
            check=True,
            env={"PATH": "/usr/bin:/bin", "PENNY_BUILD_JOBS": "8"},
        )
        values = dict(line.split("=", 1) for line in run.stdout.splitlines())
        self.assertEqual(values["MAX_JOBS"], "8")
        run = subprocess.run(
            ["bash", "-c", script],
            capture_output=True,
            text=True,
            check=True,
            env={
                "PATH": "/usr/bin:/bin",
                "TORCH_CUDA_ARCH_LIST": "12.0",
            },
        )
        values = dict(line.split("=", 1) for line in run.stdout.splitlines())
        self.assertEqual(values["TORCH_CUDA_ARCH_LIST"], "12.0")


class GrafanaLiveValidationTests(unittest.TestCase):
    """The two contract names, the rules the Rust publisher applies, and no echo."""

    def check(self, name: str, value: str) -> str:
        return pc.validate_value(pc.specs_for("native")[name], value, "test")

    def refused(self, name: str, value: str) -> str:
        with self.assertRaises(pc.ConfigError) as caught:
            self.check(name, value)
        return str(caught.exception)

    def test_blank_means_off_and_is_not_a_refusal(self):
        # Every one of these settings is optional: the empty value is the switch,
        # not a mistake, and it normalizes to nothing at all.
        for name in pc.GRAFANA_LIVE_KEYS:
            self.assertEqual(self.check(name, ""), "")

    def test_a_push_destination_is_a_plain_live_url(self):
        for good in (
            "wss://grafana.example.org/api/live/push/pennyroyal",
            "ws://localhost:3000/api/live/push/pennyroyal",
            # A reverse-proxy prefix in front of the fixed route is the operator's.
            "wss://host.example:8443/grafana/api/live/push/pennyroyal",
            "wss://[::1]:3000/api/live/push/stream-1",
            # A link-local address with a percent-encoded zone id is a local one.
            "ws://[fe80::1%25eth0]/api/live/push/a_b-C9",
        ):
            with self.subTest(value=good):
                self.assertEqual(self.check(pc.GRAFANA_LIVE_URL_KEY, good), good)

    def test_a_push_destination_carries_no_credential_and_no_junk(self):
        for junk in (
            # The two schemes a copy-paste from an address bar produces.
            "https://grafana.example.org/api/live/push/pennyroyal",
            "wss:/grafana.example.org/api/live/push/pennyroyal",
            # The route, with an id and without one.
            "wss://grafana.example.org/api/live/push",
            "wss://grafana.example.org/api/live/push/",
            # A credential in each of the three places it tends to land.
            "wss://token:secret@host/api/live/push/pennyroyal",
            "wss://host/api/live/push/pennyroyal?token=abc",
            "wss://host/api/live/push/pennyroyal#abc",
            # A stream id of letters, digits, '-' and '_' only: a dotted id and a
            # second segment both die at the publisher, so they die here.
            "wss://host/api/live/push/pennyroyal.prod",
            "wss://host/api/live/push/a/b",
            "wss://host/api/live/push/café",
            # A port that is not a port: words, zero, a leading zero, too many digits.
            "wss://host:port/api/live/push/pennyroyal",
            "wss://host:0/api/live/push/pennyroyal",
            "wss://host:08443/api/live/push/pennyroyal",
            "wss://host:999999/api/live/push/pennyroyal",
            # Not one address, the wrong route, an upper-cased scheme, padding.
            "wss://host/api/live/push/a b",
            "wss://host/other/path",
            "http://[::1]",
            "WSS://host/api/live/push/pennyroyal",
            " wss://host/api/live/push/pennyroyal",
            "   ",
        ):
            with self.subTest(value=junk):
                self.assertRaises(
                    pc.ConfigError, self.check, pc.GRAFANA_LIVE_URL_KEY, junk
                )

    def test_the_token_setting_names_a_file_and_not_the_token(self):
        for good in (
            "/run/secrets/grafana-live.token",
            "/var/lib/pennyroyal/live token",
        ):
            with self.subTest(value=good):
                self.assertEqual(
                    self.check(pc.GRAFANA_LIVE_TOKEN_FILE_KEY, good), good
                )
        for junk in (
            # The value pasted where the path belongs, in both shapes it ships in.
            "gglc_1abcdef2345678",
            "1:abcdef1234567890",
            # A path the runtime would resolve against whatever directory it
            # starts in, and a '~' no shell is going to expand for it.
            "grafana-live.token",
            "run/secrets/grafana-live.token",
            "~/grafana-live.token",
            # Padding is a different file than the one that was typed.
            " /run/secrets/grafana-live.token ",
            "two\nlines",
        ):
            with self.subTest(value=junk):
                self.assertRaises(
                    pc.ConfigError, self.check, pc.GRAFANA_LIVE_TOKEN_FILE_KEY, junk
                )

    def test_a_refusal_never_shows_the_value_it_refused(self):
        # A refused Live value is likely to BE the secret, and the same words are
        # printed to a terminal, written to a log and pasted into an issue.
        secret = "SENTINELcredential"
        for name, junk in (
            (pc.GRAFANA_LIVE_URL_KEY, f"wss://user:{secret}@host/api/live/push/x"),
            (pc.GRAFANA_LIVE_URL_KEY, f"wss://host/api/live/push/x?token={secret}"),
            (pc.GRAFANA_LIVE_URL_KEY, f" wss://host/api/live/push/x {secret}"),
            (pc.GRAFANA_LIVE_TOKEN_FILE_KEY, secret),
            (pc.GRAFANA_LIVE_TOKEN_FILE_KEY, f"1:{secret}"),
            (pc.GRAFANA_LIVE_TOKEN_FILE_KEY, f"/run/secrets/{secret} "),
        ):
            with self.subTest(name=name, value=junk):
                self.assertNotIn(secret, self.refused(name, junk))

    def test_both_names_are_named_in_their_own_refusal_without_a_default(self):
        # Off by default is not a default this utility writes: nothing saved is
        # nothing exported, and neither question belongs in a first run.
        import penny_setup as ps

        for name in pc.GRAFANA_LIVE_KEYS:
            self.assertIn(name, self.refused(name, "nonsense"))
            for mode in ("native", "container"):
                spec = pc.specs_for(mode)[name]
                self.assertTrue(spec.advanced, name)
                self.assertEqual(spec.default, "", name)
            self.assertNotIn(name, ps.ordered_names("native"))
            self.assertNotIn(name, ps.ordered_names("container"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
