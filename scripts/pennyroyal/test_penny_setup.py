"""CPU-only tests for the interactive setup front end.

Run from anywhere with:  python3 scripts/pennyroyal/test_penny_setup.py

Fixtures are temporary; nothing is downloaded, installed, started, or deleted.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "pennyroyal"
sys.path.insert(0, str(SCRIPTS))

import penny_config as pc  # noqa: E402
import penny_setup as ps  # noqa: E402

# Same metadata shapes the qualified checkpoints ship (architectures plus
# model_type and text_config.model_type).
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
# Both DFlash2 drafts ship as DFlash2DraftModel over a Qwen3 backbone; the
# metadata names Pennyroyal compares on are the draft's own.
DFLASH2_ARCH = {
    "architectures": ["DFlash2DraftModel"],
    "model_type": "qwen3",
    "dflash_config": {"target_layer_ids": [5, 15, 25, 35, 45]},
}


def make_executable(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    path.chmod(0o755)


def saved_settings(output: str) -> Path:
    """The settings file the wizard said it saved (its 'Saved ...' line).

    The prompt's Choice label has no trailing newline, so the 'Saved' text
    can sit at the end of the last 'Choice (...): ' line: search anywhere.
    """
    marker = "Saved "
    index = output.rfind(marker)
    assert index != -1, output
    return Path(output[index + len(marker) :].splitlines()[0].strip())


def printed_launch_dir(output: str) -> Path:
    """The launch directory named in the printed 'Start it with' command."""
    for line in output.splitlines():
        if line.startswith("Start it with: "):
            parts = shlex.split(line[len("Start it with: ") :])
            return Path(parts[1])
    raise AssertionError(f"no printed start command in:\n{output}")


class FixtureMixin(unittest.TestCase):
    """One reusable layout: repo with stub recipes, venv, model dirs, caches.

    GPU discovery and the home directory are always mocked or redirected; no
    test touches the host GPU query or the real account's cache defaults.
    """

    def setUp(self) -> None:
        patcher = mock.patch.object(
            pc, "discover_gpus", return_value=([], "mocked: no GPUs")
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.fake_home = self.base0 = None
        self._stack = context = __import__("contextlib").ExitStack()
        self.addCleanup(context.close)
        base = Path(self.mkdtemp())
        self.base = base
        self.repo = base / "repo"
        for recipe in pc.RECIPE_BY_PROFILE.values():
            stub = self.repo / "configs" / "pennyroyal" / recipe
            make_executable(stub, "#!/usr/bin/env bash\nexit 0\n")
        # The beta configurator generates the container launch files from the
        # shipped examples, so the fixture repo carries them (by reference).
        (self.repo / "docker" / "pennyroyal").mkdir(parents=True)
        (self.repo / "docker" / "pennyroyal" / "launch").symlink_to(
            ROOT / "docker" / "pennyroyal" / "launch"
        )
        self.venv = base / "venv with space"
        make_executable(self.venv / "bin" / "sglang", "#!/usr/bin/env bash\nexit 0\n")
        make_executable(self.venv / "bin" / "python", "#!/usr/bin/env bash\nexit 0\n")
        self.models = base / "models root"
        self.next_model = self.models / "Flash Next [v1]"
        self.dense_model = self.models / "Qwen3.8-27B-FP8 (block)"
        self.draft_model = self.models / "DFlash2 $draft"
        self.next_draft = self.models / "Flash Next DFlash2 (draft)"
        self.custom_model = self.models / "custom-quant $'odd'"  # spaces, $ and quotes
        for directory, payload in (
            (self.next_model, NEXT_ARCH),
            (self.dense_model, DENSE_ARCH),
            (self.draft_model, DENSE_ARCH),
            (self.next_draft, DFLASH2_ARCH),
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


class AnswersByLabel:
    """A stdin that answers the question the wizard just printed, not a line count.

    A positional answer list makes a test about two settings depend on the order
    of every other question the wizard has, and on how many follow-up prompts one
    menu emits. Anything not named here takes its default, and anything the wizard
    must have an answer for is named by the label it prints.
    """

    def __init__(self, stream, answers: dict[str, str], default: str = "") -> None:
        self.stream, self.answers, self.default, self.position = (
            stream,
            answers,
            default,
            0,
        )

    def readline(self, *args) -> str:
        text = self.stream.getvalue()[self.position :]
        self.position = len(self.stream.getvalue())
        for label, answer in self.answers.items():
            if label in text:
                return answer + "\n"
        return self.default + "\n"


def launched_cache_flags(plan) -> list[str]:
    """The cache arguments the exported environment produces, via the shared helper.

    Every launch path builds its flags from these two variables through
    configs/pennyroyal/mm-preprocess-cache.sh, so the values a save exports are
    what a real launch would receive: run through the helper itself, they say
    whether the saved decision actually reached the server command line.
    """
    from test_penny_config import run_helper

    return run_helper(
        directory=plan.env.get(pc.MM_CACHE_DIR_KEY, ""),
        budget=plan.env.get(pc.MM_CACHE_SIZE_KEY, ""),
    )["args"]


class GpuDiscoveryTests(unittest.TestCase):
    def test_present(self):
        gpus, note = pc.discover_gpus(
            runner=lambda: ("0, NVIDIA RTX PRO 6000\n1, NVIDIA Secondary\n")
        )
        self.assertEqual(note, "")
        self.assertEqual([gpu.index for gpu in gpus], ["0", "1"])
        self.assertIn("RTX PRO 6000", gpus[0].label())

    def test_absent_tool_falls_back_to_manual_input(self):
        with mock.patch("shutil.which", return_value=None):
            gpus, note = pc.discover_gpus()
        self.assertEqual(gpus, [])
        self.assertIn("nvidia-smi was not found", note)

    def test_failing_query_is_reported_not_raised(self):
        def boom() -> str:
            raise RuntimeError("driver busy")

        gpus, note = pc.discover_gpus(runner=boom)
        self.assertEqual(gpus, [])
        self.assertIn("driver busy", note)
        gpus, note = pc.discover_gpus(runner=lambda: "no gpu rows here")
        self.assertEqual(gpus, [])
        self.assertIn("manually", note)


class SetupSessionTests(FixtureMixin):
    """The wizard writes the same file the non-interactive path validates."""

    def advanced_answers(self, mode: str, overrides: dict[str, str]) -> list[str]:
        """One answer per advanced question, in the order the wizard asks them."""
        return [
            overrides.get(name, "") for name in ps.ordered_names(mode, advanced=True)
        ]

    def run_setup(
        self,
        answers: list[str],
        existing: str | None = None,
        config_path: Path | None = None,
        home: Path | None = None,
        environ: dict[str, str] | None = None,
    ) -> tuple[int, str, Path]:
        path = config_path or self.config_path
        if existing is not None:
            path.write_text(existing)
        out = io.StringIO()
        prompt = ps.Prompt(
            stdin=io.StringIO("".join(line + "\n" for line in answers)), stdout=out
        )
        code = ps.run_session(
            "native",
            path,
            dict(environ or {}),
            prompt,
            self.repo,
            home=home or self.base / "isolated-home",
        )
        output = out.getvalue()
        if code == 0:
            # A save is a NEW timestamped file, not the input path: hand back
            # the exact file the wizard says it wrote (the printed line under
            # test, like everything else here).
            return code, output, saved_settings(output)
        return code, output, path

    def basics(
        self,
        target: str,
        *,
        draft: str | None = None,
        hicache: str = "",
        nixl: str = "",
    ) -> list[str]:
        """Answers for REPO_ROOT, VENV_PATH, TARGET[_DRAFT], the NIXL disk-tier
        menu, CACHE_BASE, NIXL_STORAGE_BASE, GPU, the NIXL byte budget, the RAM
        (HiCache) size, and the media menu; defaults stay blank. hicache ''
        means 'keep the profile's recipe default' and nixl '' keeps the disk
        tier on, the qualified default."""
        answers = ["", str(self.venv), target]
        if draft is not None:
            answers.append(draft)
        answers.append(nixl)
        return answers + ["", str(self.nixl), "0", "0", hicache, ""]

    def test_full_flow_writes_a_file_the_launcher_accepts(self):
        code, output, path = self.run_setup(
            ["next"] + self.basics(str(self.next_model)) + ["n", "y"]
        )
        self.assertEqual(code, 0, output)
        self.assertIn("next command:", output)
        # Cache defaults came from the isolated home, never the real account.
        self.assertIn(str(self.base / "isolated-home"), output)
        self.assertNotIn(str(Path.home()), output.split("next command:")[0])
        saved = pc.read_env_file(path)
        self.assertEqual(saved["TARGET_MODEL"], str(self.next_model))
        self.assertEqual(saved[pc.PROFILE_KEY], "next")
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        plan = pc.build_plan(
            "native", pc.load_config("native", path, {}, self.repo), {}
        )
        self.assertEqual(plan.errors, [])

    def test_cancellation_and_eof_write_nothing(self):
        with self.assertRaises(ps.Cancelled):
            self.run_setup(["next", "q"])
        self.assertFalse(self.config_path.exists())
        with self.assertRaises(ps.Cancelled):
            self.run_setup(["next"])  # EOF at the first free answer
        self.assertFalse(self.config_path.exists())

    def test_no_confirmation_means_no_write(self):
        code, output, path = self.run_setup(
            ["next"] + self.basics(str(self.next_model)) + ["n", "n"]
        )
        self.assertEqual(code, 3, output)
        self.assertFalse(path.exists())
        self.assertIn("nothing was written", output)

    def test_rerun_loads_choices_and_preserves_unknown_keys(self):
        existing = (
            f"{pc.PROFILE_KEY}=next\n"
            f"TARGET_MODEL={pc.quote_value(str(self.next_model))}\n"
            f"CUSTOM_TOOL={pc.quote_value('keep $this # here')}\n"
            "MAX_RUNNING_REQUESTS=6\n"
        )
        code, output, path = self.run_setup(
            [""] + self.basics("") + ["n", "y"], existing=existing
        )
        self.assertEqual(code, 0, output)
        saved = pc.read_env_file(path)
        self.assertEqual(saved["CUSTOM_TOOL"], "keep $this # here")
        self.assertEqual(saved["MAX_RUNNING_REQUESTS"], "6")
        self.assertIn("unrecognized key kept", output)

    def test_declining_writes_no_new_file_and_keeps_the_previous(self):
        # A valid saved file: the save gate passes and the confirmation alone
        # decides; declining leaves the previous file byte- and mode-identical
        # and creates no new file either.
        existing = (
            f"{pc.PROFILE_KEY}=next\n"
            f"TARGET_MODEL={pc.quote_value(str(self.next_model))}\n"
            f"CACHE_BASE={pc.quote_value(str(self.cache))}\n"
            f"NIXL_STORAGE_BASE={pc.quote_value(str(self.nixl))}\n"
        )
        code, output, path = self.run_setup(
            ["", "", str(self.venv), "", "", "", "", "0", "0", "", "", "n", "n"],
            existing=existing,
        )
        self.assertEqual(code, 3, output)
        self.assertIn("Save a new settings file as", output)
        self.assertEqual(path.read_bytes(), existing.encode())
        self.assertEqual(list(self.base.glob("pennyroyal-*.env")), [])

    def test_invalid_menu_selection_is_reasked_until_valid(self):
        # The numbered profile menu prints BEFORE the question; a junk answer
        # re-asks (no silent fallback) and selecting "3" picks 27b. The media
        # preprocessing row is a menu too: entering it gives cpu, never a
        # cuda id inferred from the host GPU index.
        code, output, path = self.run_setup(
            ["not-a-number", "3"]
            + self.basics(str(self.dense_model), draft=str(self.draft_model))
            + ["n", "y"]
        )
        self.assertEqual(code, 0, output)
        self.assertEqual(pc.read_env_file(path)[pc.PROFILE_KEY], "27b")
        self.assertIn("Pick one of the listed numbers", output)
        menu = output.split("Model profile:")[1].split("Choice (")[0]
        self.assertLess(menu.index("[1] next"), menu.index("[3] 27b"))
        self.assertIn("Media preprocessing device", output)
        self.assertEqual(pc.read_env_file(path)["SGLANG_MM_PREPROCESS_DEVICE"], "cpu")

    def test_enter_keeps_the_numbered_default_everywhere(self):
        # Blank lines at every menu keep the documented default: the current
        # default profile (Flash-Next native MTP + FR-Spec), media cpu,
        # advanced declined, save confirmed. That profile needs no draft, so
        # the wizard never asks for one.
        code, output, path = self.run_setup(
            [""] + self.basics(str(self.next_model)) + ["", ""]
        )
        self.assertEqual(code, 0, output)
        saved = pc.read_env_file(path)
        self.assertEqual(saved[pc.PROFILE_KEY], "next")
        self.assertEqual(saved["SGLANG_MM_PREPROCESS_DEVICE"], "cpu")
        self.assertNotIn("MAX_RUNNING_REQUESTS", saved)
        self.assertIn("Saved ", output)

    def test_gpu_menu_numbers_map_to_device_indexes_not_positions(self):
        # Choice [1] may mean GPU 0: the row text names the real index and the
        # saved value is that index, while Enter preserves the existing saved
        # GPU and the manual row accepts a UUID.
        with mock.patch.object(
            pc,
            "discover_gpus",
            return_value=(
                [
                    pc.Gpu(index="0", name="NVIDIA RTX PRO 6000"),
                    pc.Gpu(index="1", name="NVIDIA Secondary"),
                ],
                "",
            ),
        ):
            gpu_answers = self.basics(str(self.next_model))
            gpu_answers[6] = "2"  # menu row 2 = GPU index 1
            code, output, path = self.run_setup(["next"] + gpu_answers + ["n", "y"])
            self.assertEqual(code, 0, output)
            self.assertIn("[1] GPU index 0 — NVIDIA RTX PRO 6000", output)
            self.assertIn("[2] GPU index 1 — NVIDIA Secondary", output)
            self.assertIn("[3] type another index or UUID", output)
            self.assertEqual(pc.read_env_file(path)["GPU"], "1")
            # Manual row accepts a UUID verbatim.
            gpu_answers = self.basics(str(self.next_model))
            gpu_answers[6] = "3"  # manual row, then the UUID
            code, output, path = self.run_setup(
                ["next"]
                + gpu_answers[:6]
                + ["3", "GPU-abcdef01-2345-6789-abcd-ef0123456789"]
                + gpu_answers[7:]
                + ["n", "y"]
            )
            self.assertEqual(code, 0, output)
            self.assertEqual(
                pc.read_env_file(path)["GPU"],
                "GPU-abcdef01-2345-6789-abcd-ef0123456789",
            )
        # With an existing GPU=1 saved, Enter on the menu preserves it.
        existing = (
            f"{pc.PROFILE_KEY}=next\n"
            f"TARGET_MODEL={pc.quote_value(str(self.next_model))}\n"
            f"CACHE_BASE={pc.quote_value(str(self.cache))}\n"
            f"NIXL_STORAGE_BASE={pc.quote_value(str(self.nixl))}\n"
            "GPU=1\n"
        )
        with mock.patch.object(
            pc,
            "discover_gpus",
            return_value=([pc.Gpu(index="0", name="NVIDIA RTX PRO 6000")], ""),
        ):
            gpu_answers = self.basics("")
            gpu_answers[6] = ""  # Enter keeps the saved GPU=1
            code, output, path = self.run_setup(
                [""] + gpu_answers + ["n", "y"], existing=existing
            )
            self.assertEqual(code, 0, output)
            # The saved GPU is not a listed menu row here (only index 0 is
            # visible), so Enter honestly keeps the current value.
            self.assertIn("Enter keeps the current value (1)", output)
            self.assertEqual(pc.read_env_file(path)["GPU"], "1")

    def test_container_mode_shows_the_same_numbered_menus_and_valid_file(self):
        # Config parity: the container wizard offers the identical numbered
        # menus (profile, fixed choices, yes/no gates) and its saved .env-style
        # file validates through the shared parser like the native one.
        host_root = self.base / "host models"
        host_root.mkdir()
        (self.base / "cache").mkdir(exist_ok=True)
        (self.base / "nixl").mkdir(exist_ok=True)
        # Give the fixture repo a compose file and the profile's default
        # target under the mount so the shared validator passes, exactly as a
        # real starter .env would.
        compose = self.repo / pc.COMPOSE_RELPATH
        compose.parent.mkdir(parents=True, exist_ok=True)
        compose.write_text("services: {}\n")
        (
            host_root / pc.CONTAINER_DEFAULT_TARGET["next"].removeprefix("/models/")
        ).mkdir(parents=True)
        names = [n for n in ps.ordered_names("container") if n != "DRAFT_MODEL"]
        given = {
            "HOST_MODELS_ROOT": str(host_root),
            "HOST_CACHE_BASE": str(self.base / "cache"),
            "HOST_NIXL_STORAGE_BASE": str(self.base / "nixl"),
        }
        # After the fields: the advanced gate (Enter keeps its default 'no')
        # and the save gate (Enter keeps its default 'yes').
        answers = ["1"] + [given.get(n, "") for n in names] + ["", ""]
        out = io.StringIO()
        prompt = ps.Prompt(stdin=io.StringIO("\n".join(answers) + "\n"), stdout=out)
        code = ps.run_session(
            "container",
            self.config_path,
            {},
            prompt,
            self.repo,
            home=self.base / "isolated-home",
        )
        output = out.getvalue()
        self.assertEqual(code, 0, output)
        self.assertIn("Model profile:\n  [1] next", output)
        self.assertIn("Media preprocessing device (cpu or cuda:N):\n  [1] cpu", output)
        self.assertIn("  [1] yes\n  [2] no", output)
        settings = saved_settings(output)
        self.assertNotEqual(settings, self.config_path)  # a NEW file
        saved = pc.read_env_file(settings)
        self.assertEqual(saved[pc.PROFILE_KEY], "next")
        self.assertEqual(saved["NVIDIA_GPU"], "0")
        plan = pc.build_plan(
            "container",
            pc.load_config("container", settings, {}, self.repo),
            {},
            repo_root=self.repo,
        )
        self.assertEqual(plan.errors, [])
        # Cancel at the save gate writes nothing, same as native.
        cancel = self.base / "cancel.env"
        answers = (
            ["1"] + [given.get(n, "") for n in names] + ["", "2"]
        )  # save gate: pick row 2 = no
        out2 = io.StringIO()
        code = ps.run_session(
            "container",
            cancel,
            {},
            ps.Prompt(stdin=io.StringIO("\n".join(answers) + "\n"), stdout=out2),
            self.repo,
            home=self.base / "isolated-home",
        )
        self.assertEqual(code, 3, out2.getvalue())
        self.assertFalse(cancel.exists())
        self.assertEqual(list(self.base.glob("cancel-*.env")), [])

    def test_malformed_saved_gpu_is_named_not_crashed(self):
        # Parent's repro: saved GPU='bad gpu' + discovered GPU 0, then Enter.
        # The old code assigned the junk value straight from the menu and the
        # later _candidate_config validation raised an uncaught ConfigError.
        # Now the shared validator rejects the saved value (naming the rule),
        # Enter falls back to the documented default, and the file stays valid.
        existing = (
            f"{pc.PROFILE_KEY}=next\n"
            f"TARGET_MODEL={pc.quote_value(str(self.next_model))}\n"
            f"CACHE_BASE={pc.quote_value(str(self.cache))}\n"
            f"NIXL_STORAGE_BASE={pc.quote_value(str(self.nixl))}\n"
            f"GPU={pc.quote_value('bad gpu')}\n"
        )
        with mock.patch.object(
            pc,
            "discover_gpus",
            return_value=([pc.Gpu(index="0", name="NVIDIA RTX PRO 6000")], ""),
        ):
            answers = self.basics("")
            answers[6] = ""  # Enter at the GPU menu
            code, output, path = self.run_setup(
                [""] + answers + ["n", "y"], existing=existing
            )
            self.assertEqual(code, 0, output)
            self.assertIn("where a device belongs", output)
            self.assertIn("Enter will use the default instead", output)
            self.assertEqual(pc.read_env_file(path)["GPU"], "0")
            # Retry path: the operator can still override with a typed value.
            answers = self.basics("")
            answers[6] = "2"  # manual row, then an explicit UUID
            code, output, path = self.run_setup(
                [""]
                + answers[:6]
                + ["2", "GPU-deadbeef-0000"]
                + answers[7:]
                + ["n", "y"],
                existing=existing,
            )
            self.assertEqual(code, 0, output)
            self.assertEqual(pc.read_env_file(path)["GPU"], "GPU-deadbeef-0000")
            # Cancellation at the GPU menu still writes nothing.
            stale = self.base / "stale-gpu.env"
            answers = self.basics("")
            answers[6] = "q"
            with self.assertRaises(ps.Cancelled):
                self.run_setup(
                    [""] + answers[:6] + ["q"], existing=existing, config_path=stale
                )
            self.assertEqual(stale.read_text(), existing)

    def test_valid_off_list_saved_uuid_stays_the_enter_default(self):
        # The rejection above must not regress the preserved case: a valid
        # UUID of a device that is not in the discovered list is still a legal
        # saved value and Enter keeps it verbatim.
        existing = (
            f"{pc.PROFILE_KEY}=next\n"
            f"TARGET_MODEL={pc.quote_value(str(self.next_model))}\n"
            f"CACHE_BASE={pc.quote_value(str(self.cache))}\n"
            f"NIXL_STORAGE_BASE={pc.quote_value(str(self.nixl))}\n"
            "GPU=GPU-abcdef01-2345-6789-abcd-ef0123456789\n"
        )
        with mock.patch.object(
            pc,
            "discover_gpus",
            return_value=([pc.Gpu(index="0", name="NVIDIA RTX PRO 6000")], ""),
        ):
            answers = self.basics("")
            answers[6] = ""  # Enter
            code, output, path = self.run_setup(
                [""] + answers + ["n", "y"], existing=existing
            )
            self.assertEqual(code, 0, output)
            self.assertNotIn("may not contain", output)
            self.assertIn("Enter keeps the current value", output)
            self.assertEqual(
                pc.read_env_file(path)["GPU"],
                "GPU-abcdef01-2345-6789-abcd-ef0123456789",
            )

    def test_yes_no_gates_are_numbered_and_cancel_without_writes(self):
        # The save gate is a menu too: choosing 'no' writes nothing, and the
        # advanced gate's default is 'no'.
        code, output, path = self.run_setup(
            ["next"] + self.basics(str(self.next_model)) + ["n", "2"]
        )
        self.assertEqual(code, 3, output)
        self.assertFalse(path.exists())
        self.assertIn("nothing was written", output)
        self.assertIn("  [1] yes\n  [2] no", output)

    def test_the_width_policy_is_asked_once_and_saved(self):
        # One question in the advanced section, a numbered menu of the three
        # approved policies, and the choice lands in the file the launcher reads
        # with the plan saying what it selects. Declining the advanced section
        # never asks and never writes it: absence stays 'the recipe decides'.
        code, output, path = self.run_setup(
            ["next"] + self.basics(str(self.next_model)) + ["n", "y"]
        )
        self.assertEqual(code, 0, output)
        # Declined: the menu was never printed and nothing was saved, so the
        # recipe's own qualified policy stays in charge of the launch.
        self.assertNotIn("[3] fixed-w4", output)
        self.assertNotIn("PENNY_MTP_POLICY", pc.read_env_file(path))
        advanced = [
            "",  # PLE placement menu: Enter keeps ram
            str(self.base / "ple-snap"),  # snapshot path (free text, never empty)
            "",  # WSL2 host memory
            "",  # image cache directory: blank leaves it off
            "",  # image cache budget: blank keeps the runtime's own default
            "",  # forward tools
            "3",  # MTP width policy: the third menu row
            "",  # capacity, slots and KV cap: recipe defaults
            "",
            "",
            "",  # Grafana Live: blank destination, so no token file question
            "",  # TP ranks and build jobs: recipe defaults
            "",
            "/opt/nixl",  # the free-text paths below have no default to keep
            str(self.venv / "bin" / "sglang"),
            str(self.venv / "bin" / "python"),
        ]
        code, output, path = self.run_setup(
            ["next"] + self.basics(str(self.next_model)) + ["y"] + advanced + ["y"]
        )
        self.assertEqual(code, 0, output)
        menu = output.split("MTP width policy")[1].split("Choice (")[0]
        self.assertIn("[1] tiered", menu)
        self.assertIn("[2] adaptive", menu)
        self.assertIn("[3] fixed-w4", menu)
        self.assertIn("block 4 at every concurrency", output)
        self.assertEqual(pc.read_env_file(path)["PENNY_MTP_POLICY"], "fixed-w4")
        plan = pc.build_plan(
            "native",
            pc.load_config("native", path, {}, self.repo),
            {},
            repo_root=self.repo,
        )
        self.assertEqual(plan.errors, [])
        self.assertIn(
            "MTP width policy: fixed-w4 — block 4 at every concurrency",
            "\n".join(plan.summary),
        )
        # A rerun offers the saved choice as the menu default, so the answer
        # survives setup instead of resetting to the qualified default: Enter
        # here keeps fixed-w4 even though tiered is the recipe's own choice.
        code, output, path = self.run_setup(
            [""]
            + self.basics(str(self.next_model))
            + ["y"]
            + [
                advanced[0],
                advanced[1],
                advanced[2],
                advanced[3],
                advanced[4],
                advanced[5],
                "",
            ]
            + advanced[7:]
            + ["y"],
            existing=f"{pc.PROFILE_KEY}=next\n"
            f"TARGET_MODEL={pc.quote_value(str(self.next_model))}\n"
            f"CACHE_BASE={pc.quote_value(str(self.cache))}\n"
            f"NIXL_STORAGE_BASE={pc.quote_value(str(self.nixl))}\n"
            "PENNY_MTP_POLICY=fixed-w4\n",
        )
        self.assertEqual(code, 0, output)
        self.assertIn("Choice (Enter keeps [3] fixed-w4", output)
        self.assertEqual(pc.read_env_file(path)["PENNY_MTP_POLICY"], "fixed-w4")
        # A saved native value does not obstruct the other profiles: 27b routes
        # its own width, so setup neither asks about the selector nor refuses to
        # save it. The key rides along unread, exactly as it does in a file an
        # operator later switches back to a native profile with.
        code, output, path = self.run_setup(
            ["3"]
            + self.basics(str(self.dense_model), draft=str(self.draft_model))
            + ["n", "y"],
            existing=f"{pc.PROFILE_KEY}=27b\n"
            f"TARGET_MODEL={pc.quote_value(str(self.dense_model))}\n"
            f"DRAFT_MODEL={pc.quote_value(str(self.draft_model))}\n"
            f"CACHE_BASE={pc.quote_value(str(self.cache))}\n"
            f"NIXL_STORAGE_BASE={pc.quote_value(str(self.nixl))}\n"
            "PENNY_MTP_POLICY=fixed-w4\n",
            config_path=self.base / "hidden.env",
        )
        self.assertEqual(code, 0, output)
        asked = output.split("Review")[0]
        self.assertNotIn("MTP width policy", asked)
        self.assertNotIn("Fix one setting", output)
        self.assertEqual(pc.read_env_file(path)["PENNY_MTP_POLICY"], "fixed-w4")
        plan = pc.build_plan(
            "native",
            pc.load_config("native", path, {"PENNY_MTP_POLICY": "adaptive"}, self.repo),
            {"PENNY_MTP_POLICY": "adaptive"},
            repo_root=self.repo,
        )
        self.assertEqual(plan.errors, [])
        self.assertEqual(
            [line for line in plan.summary if "MTP width policy" in line], []
        )

    def test_entering_the_width_policy_leaves_the_choice_to_the_recipe(self):
        # The width policy is the one closed-set setting with no default of this
        # utility's own, so Enter cannot be asked to freeze one of the three rows:
        # it has to mean 'the recipe answers'. Nothing is saved and the plan says
        # so for the topology in hand; a saved choice is still kept by Enter, and a
        # saved blank stays a blank, which suppresses the shell in a way that
        # absence does not.
        advanced = [
            "",  # PLE placement
            str(self.base / "ple-snap"),  # snapshot path
            "",  # WSL2 host memory
            "",  # image cache directory
            "",  # image cache budget
            "",  # forward tools
            "",  # MTP width policy: Enter, no row chosen
            "",
            "",
            "",  # capacity, slots, KV cap
            "",  # Grafana Live destination: blank, so no token file question
            "",  # TP ranks
            "",  # build jobs
            "/opt/nixl",
            str(self.venv / "bin" / "sglang"),
            str(self.venv / "bin" / "python"),
        ]
        code, output, path = self.run_setup(
            ["next"] + self.basics(str(self.next_model)) + ["y"] + advanced + ["y"]
        )
        self.assertEqual(code, 0, output)
        self.assertIn("Choice (Enter keeps the default", output)
        self.assertNotIn("PENNY_MTP_POLICY", pc.read_env_file(path))
        plan = pc.build_plan(
            "native",
            pc.load_config("native", path, {}, self.repo),
            {},
            repo_root=self.repo,
        )
        self.assertEqual(plan.errors, [])
        self.assertEqual(plan.origins["PENNY_MTP_POLICY"], "not set")
        line = [line for line in plan.summary if "MTP width policy" in line][0]
        self.assertIn("MTP width policy: recipe default", line)
        self.assertIn("(unset: 3.3 single-GPU FR-Spec uses fixed-w4", line)
        self.assertNotIn("--speculative", line)
        # The blank the file already carries is a decision, so Enter keeps the
        # blank (and the suppression it buys) instead of dropping the line.
        for existing_value, wanted in (("", ""), ("adaptive", "adaptive")):
            with self.subTest(existing=existing_value):
                code, output, path = self.run_setup(
                    [""] + self.basics(str(self.next_model)) + ["y"] + advanced + ["y"],
                    existing=f"{pc.PROFILE_KEY}=next\n"
                    f"TARGET_MODEL={pc.quote_value(str(self.next_model))}\n"
                    f"CACHE_BASE={pc.quote_value(str(self.cache))}\n"
                    f"NIXL_STORAGE_BASE={pc.quote_value(str(self.nixl))}\n"
                    f"PENNY_MTP_POLICY={existing_value}\n",
                    config_path=self.base / f"kept-{wanted or 'blank'}.env",
                )
                self.assertEqual(code, 0, output)
                saved = pc.read_env_file(path)
                self.assertIn("PENNY_MTP_POLICY", saved)
                self.assertEqual(saved["PENNY_MTP_POLICY"], wanted)

    def test_media_menu_shows_cpu_model_gpu_saved_and_manual_rows(self):
        base = self.basics(str(self.next_model))
        # cuda:1 is a dedicated second card, so the device selection has to name
        # two of them for this launch to be ready (the recipe's own sizing).
        base[6] = "0,1"
        # Menu rows carry human labels (never the __manual__ sentinel):
        # [1] cpu, [2] cuda:0 (the model's GPU), [3] another GPU. Selecting
        # the manual row asks for a NUMERIC logical index and stores cuda:N;
        # 'cuda:1' typed by hand also lands on cuda:1; junk is re-asked.
        code, output, path = self.run_setup(
            ["next"]
            + base[:9]
            + ["3", "junk", "1"]
            + [
                "y",  # yes to the advanced section
                "",  # PLE placement menu: Enter keeps ram
                "/nvme-unused-with-ram",  # free-text path stays free text
                "",  # WSL2 host memory: Enter keeps false
                "",  # image cache directory: blank leaves it off
                "",  # image cache budget: blank keeps the runtime's own default
                "",  # forward tools: Enter keeps true
                "",  # MTP width policy: Enter keeps the qualified tiered
                "",
                "",
                "",
                "",
                "",  # Grafana Live: a blank destination asks no token question
                "",
                "",  # capacity/TP/build jobs: Enter = blank
                "/opt/nixl",  # advanced free-text paths below...
                str(self.venv / "bin" / "sglang"),
                str(self.venv / "bin" / "python"),
                "y",
            ]
        )  # ...then save
        self.assertEqual(code, 0, output)
        self.assertIn("[1] cpu — media preprocessing on the CPU", output)
        self.assertIn("[2] cuda:0 — GPU 0, the model's GPU", output)
        self.assertIn("[3] another GPU", output)
        self.assertNotIn("__manual__", output)
        self.assertIn("NOT the host GPU index", output)
        self.assertIn("must be cpu or cuda:N, got 'cuda:junk'", output)
        saved = pc.read_env_file(path)
        self.assertEqual(saved["SGLANG_MM_PREPROCESS_DEVICE"], "cuda:1")
        # A boolean advanced key is also a menu (WSL2 host memory row).
        self.assertIn("[1] true\n  [2] false", output)
        # The kernel path is chosen automatically now: the wizard never asks,
        # nothing is saved, and no option was manufactured.
        self.assertNotIn("Online FP8", output)
        self.assertNotIn("SGLANG_SM120_ONLINE_MXFP8", saved)

    def test_saved_online_fp8_opt_out_survives_reruns_without_being_asked(self):
        base = self.basics(str(self.next_model))
        code, output, path = self.run_setup(["next"] + base + ["n", "y"])
        self.assertEqual(code, 0, output)
        saved = pc.read_env_file(path)
        self.assertNotIn("SGLANG_SM120_ONLINE_MXFP8", saved)
        # A private escape hatch in the file is kept verbatim through a rerun
        # and never re-asked.
        existing = (
            f"{pc.PROFILE_KEY}=next\n"
            + "\n".join(
                f"{key}={pc.quote_value(value)}"
                for key, value in sorted(saved.items())
                if key != pc.PROFILE_KEY
            )
            + "\nSGLANG_SM120_ONLINE_MXFP8=false\n"
        )
        code, output, path = self.run_setup(
            ["next"] + base + ["n", "y"], existing=existing
        )
        self.assertEqual(code, 0, output)
        self.assertNotIn("Online FP8", output)
        self.assertEqual(pc.read_env_file(path)["SGLANG_SM120_ONLINE_MXFP8"], "false")

    def test_wsl2_host_memory_workaround_lives_in_the_advanced_section(self):
        # Declined advanced section: the question is never asked and nothing is
        # saved, so the default allocator stays untouched.
        code, output, path = self.run_setup(
            ["next"] + self.basics(str(self.next_model)) + ["n", "y"]
        )
        self.assertEqual(code, 0, output)
        self.assertNotIn("WSL2 host-memory workaround", output)
        self.assertNotIn("SGLANG_HICACHE_TORCH_PINNED_ALLOC", pc.read_env_file(path))
        # Advanced section, answered with the established yes/no words: the
        # question carries a human explanation and saves the normalized bool.
        advanced = [
            "",
            str(self.base / "ple-snap"),
            "yes",  # WSL2 host-memory workaround
            "",  # image cache directory: blank leaves it off
            "",  # image cache budget: blank keeps the runtime's own default
            "",  # forward tools: Enter keeps true
            "",  # MTP width policy: Enter keeps the qualified tiered
            "",
            "",
            "",
            "",  # Grafana Live: blank destination, no token file question
            "",
            "",
            "/opt/nixl",
            str(self.venv / "bin" / "sglang"),
            str(self.venv / "bin" / "python"),
        ]
        code, output, path = self.run_setup(
            ["next"] + self.basics(str(self.next_model)) + ["y"] + advanced + ["y"]
        )
        self.assertEqual(code, 0, output)
        asked = output.split("Review")[0]
        self.assertIn("WSL2 host-memory workaround", asked)
        self.assertIn("pinned host memory", asked)
        self.assertIn("[1] true\n  [2] false", asked)
        saved = pc.read_env_file(path)
        self.assertEqual(saved["SGLANG_HICACHE_TORCH_PINNED_ALLOC"], "true")
        plan = pc.build_plan(
            "native",
            pc.load_config("native", path, {}, self.repo),
            {},
            repo_root=self.repo,
        )
        self.assertEqual(plan.env["SGLANG_HICACHE_TORCH_PINNED_ALLOC"], "true")
        # 'no' on the same menu is an explicit false, not a blank. The save
        # is a fresh timestamped sibling of the requested path, so the check
        # reads the file the wizard itself says it Saved (via run_setup).
        code, output, path = self.run_setup(
            ["next"]
            + self.basics(str(self.next_model))
            + ["y"]
            + advanced[:2]
            + ["no"]
            + advanced[3:]
            + ["y"],
            config_path=self.base / "wsl2-off.env",
        )
        self.assertEqual(code, 0, output)
        self.assertRegex(path.name, r"^wsl2-off-\d{8}T\d{6}(-\d+)?\.env$")
        self.assertFalse((self.base / "wsl2-off.env").exists())
        self.assertEqual(
            pc.read_env_file(path)["SGLANG_HICACHE_TORCH_PINNED_ALLOC"],
            "false",
        )

    def test_media_menu_keeps_saved_device_and_cancels_without_writes(self):
        # A saved cuda:2 (beyond the fixed rows) gets its own row and Enter
        # keeps it; 'q' anywhere on the media flow cancels with no writes;
        # an edited-out junk value is rejected and re-asked, not kept.
        # cuda:2 sits outside the one model rank, so this launch needs three
        # named devices and the answers below carry them.
        existing = (
            f"{pc.PROFILE_KEY}=next\n"
            f"TARGET_MODEL={pc.quote_value(str(self.next_model))}\n"
            f"CACHE_BASE={pc.quote_value(str(self.cache))}\n"
            f"NIXL_STORAGE_BASE={pc.quote_value(str(self.nixl))}\n"
            "SGLANG_MM_PREPROCESS_DEVICE=cuda:2\n"
        )
        keeps = self.basics("")
        keeps[6] = "0,1,2"  # cuda:2 is a third card beside the one model rank
        code, output, path = self.run_setup(
            [""] + keeps + ["n", "y"], existing=existing
        )
        self.assertEqual(code, 0, output)
        self.assertIn("[3] cuda:2 — the device saved in this file", output)
        self.assertEqual(
            pc.read_env_file(path)["SGLANG_MM_PREPROCESS_DEVICE"], "cuda:2"
        )
        # 'q' at the media menu cancels through the shared _read contract and
        # the existing file stays byte-for-byte as it was.
        with self.assertRaises(ps.Cancelled):
            self.run_setup([""] + self.basics("")[:9] + ["q"], existing=existing)
        self.assertEqual(self.config_path.read_text(), existing)
        self.assertEqual(
            len(list(self.base.glob("pennyroyal-*.env"))),
            1,
            "the cancelled run created no new settings file",
        )
        # A junk saved value cannot be kept by Enter: the menu rejects and
        # re-asks, so the invalid value never reaches the file again (the
        # extra blank line feeds the second, now-valid, menu prompt).
        broken = existing.replace("cuda:2", "GPUs")
        # First Enter would keep the junk saved value; it is rejected, the
        # second Enter is refused outright, and only an explicit pick passes.
        code, output, path = self.run_setup(
            [""] + self.basics("")[:9] + ["", "", "1"] + ["n", "y"], existing=broken
        )
        self.assertEqual(code, 0, output)
        self.assertIn("must be cpu or cuda:N, got 'GPUs'", output)
        self.assertEqual(pc.read_env_file(path)["SGLANG_MM_PREPROCESS_DEVICE"], "cpu")

    def test_saved_container_prefixed_profile_preselects_the_right_row(self):
        # Older files may hold PENNYROYAL_PROFILE=container:next. The wizard
        # normalizes it through validate_profile BEFORE the menu default and
        # the profile-target lookup, and saves the canonical name.
        existing = (
            f"{pc.PROFILE_KEY}=container:next\n"
            f"TARGET_MODEL={pc.quote_value(str(self.next_model))}\n"
            f"CACHE_BASE={pc.quote_value(str(self.cache))}\n"
            f"NIXL_STORAGE_BASE={pc.quote_value(str(self.nixl))}\n"
        )
        code, output, path = self.run_setup(
            [""] + self.basics("") + ["n", "y"], existing=existing
        )
        self.assertEqual(code, 0, output)
        self.assertIn("Enter keeps [1] next", output)
        self.assertEqual(pc.read_env_file(path)[pc.PROFILE_KEY], "next")

    def test_invalid_saved_profile_forces_a_choice_instead_of_crashing(self):
        # Enter must not return the junk saved value or crash the later
        # CONTAINER_DEFAULT_TARGET lookup: the wizard explains, re-asks, and
        # only proceeds after a valid selection.
        existing = f"{pc.PROFILE_KEY}=container:weird\n"
        # First Enter returns the menu's stated fallback ('next' here is not
        # yet a valid saved value, so choose returns it and validation runs);
        # the re-ask consumes the second answer '1' before the fields start.
        code, output, path = self.run_setup(
            ["1"] + self.basics(str(self.next_model)) + ["n", "y"], existing=existing
        )
        self.assertEqual(code, 0, output)
        self.assertIn("Saved profile is unusable", output)
        self.assertIn("unknown profile", output)
        self.assertEqual(pc.read_env_file(path)[pc.PROFILE_KEY], "next")
        # Cancelling at the re-ask writes nothing.
        stale = self.base / "stale.env"
        stale.write_text(existing)
        with self.assertRaises(ps.Cancelled):
            self.run_setup(["q"], existing=existing, config_path=stale)
        self.assertEqual(stale.read_text(), existing)

    def test_written_file_survives_spaces_and_dollars(self):
        tricky = str(self.custom_model)
        code, output, path = self.run_setup(["next"] + self.basics(tricky) + ["n", "y"])
        self.assertEqual(code, 0, output)
        self.assertEqual(pc.read_env_file(path)["TARGET_MODEL"], tricky)

    # --- Review regression cases: validate before saving -------------------

    def test_wizard_custom_config_printed_command_reloads_that_file(self):
        # Fresh Sol's reproduction: ./configure-penny --config <custom> must
        # print run-penny --config <that file>, not a bare run-penny that would
        # read the user's default instead of the file just written. A relative
        # selection resolves once, so the printed command also works from /.
        custom_dir = self.base / "chosen"
        custom_dir.mkdir()
        custom = custom_dir / "user-selected.env"
        capture = self.base / "capture"
        # The printed command names <REPO_ROOT>/run-penny, so give the fixture
        # repo the real thin launcher and the real utility it delegates to;
        # this executes the shipped scripts, not a reimplementation.
        (self.repo / "scripts").symlink_to(SCRIPTS.parent)
        shutil.copy2(ROOT / "run-penny", self.repo / "run-penny")
        stub = self.repo / "configs/pennyroyal/serve-flash-next-frspec.sh"
        stub.write_text(
            "#!/usr/bin/env bash\n"
            'printf "argv=%s\\0" "$0" > "$CAPTURE"\n'
            'printf "TARGET_MODEL=%s\\0" "${TARGET_MODEL-}" '
            '>> "$CAPTURE"\n'
        )
        stub.chmod(0o755)
        out = io.StringIO()
        prompt = ps.Prompt(
            stdin=io.StringIO(
                "".join(
                    line + "\n"
                    for line in ["next"]
                    + self.basics(str(self.next_model))
                    + ["n", "y"]
                )
            ),
            stdout=out,
        )
        with contextlib.chdir(custom_dir):
            # Selected as a relative path from its own directory: the same
            # file must be what the wizard saves, names, and prints.
            code = ps.run_session(
                "native",
                Path("user-selected.env"),
                {},
                prompt,
                self.repo,
                home=self.base / "isolated-home",
            )
        output = out.getvalue()
        self.assertEqual(code, 0, output)
        # The save wrote a NEW timestamped sibling; the file the operator
        # selected is only ever an input and stays untouched.
        saved = saved_settings(output)
        self.assertTrue(saved.is_file())
        self.assertFalse(custom.exists())
        self.assertIn(str(saved), output)
        head = (
            output.split("next command:")[0]
            .replace(str(saved), "")
            .replace(str(custom), "")
        )
        self.assertNotIn("user-selected.env\n", head)  # no bare relative echo
        printed = output.split("next command:")[1].strip().splitlines()[0]
        self.assertIn(str(saved), printed)
        run = subprocess.run(
            printed,
            shell=True,
            capture_output=True,
            text=True,
            check=False,
            cwd="/",
            env=dict(os.environ, CAPTURE=str(capture)),
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        fields = dict(
            item.split("=", 1) for item in capture.read_text().split("\0") if item
        )
        self.assertEqual(
            fields["argv"],
            str(self.repo / "configs/pennyroyal" / "serve-flash-next-frspec.sh"),
        )
        self.assertEqual(fields["TARGET_MODEL"], str(self.next_model))

    def test_saved_blank_survives_a_rerun_as_an_explicit_suppression(self):
        # A blank saved on purpose must be written back as `KEY=`, so after a
        # rerun it still suppresses an inherited value instead of quietly
        # turning back into 'absent' (which would mean 'inherit').
        existing = (
            f"{pc.PROFILE_KEY}=next\n"
            f"TARGET_MODEL={pc.quote_value(str(self.next_model))}\n"
            f"CACHE_BASE={pc.quote_value(str(self.cache))}\n"
            f"NIXL_STORAGE_BASE={pc.quote_value(str(self.nixl))}\n"
            "MAX_RUNNING_REQUESTS=\n"
        )
        code, output, path = self.run_setup(
            ["", "", str(self.venv), "", "", "", "", "0", "0", "", "", "n", "y"],
            existing=existing,
        )
        self.assertEqual(code, 0, output)
        saved = pc.read_env_file(path)
        self.assertIn("MAX_RUNNING_REQUESTS", saved)
        self.assertEqual(saved["MAX_RUNNING_REQUESTS"], "")
        # ... and it still behaves as a suppression after reload.
        plan = pc.build_plan(
            "native",
            pc.load_config("native", path, {}, self.repo),
            {"MAX_RUNNING_REQUESTS": "8"},
            repo_root=self.repo,
        )
        self.assertEqual(plan.env["MAX_RUNNING_REQUESTS"], "")
        self.assertIn("blank", plan.origins["MAX_RUNNING_REQUESTS"])

    def test_new_optional_blank_stays_absent_so_inheritance_keeps_working(self):
        # The mirror case: an optional key never saved is written as absent,
        # and absence keeps meaning 'inherit from the environment'.
        code, output, path = self.run_setup(
            ["next"] + self.basics(str(self.next_model)) + ["n", "y"]
        )
        self.assertEqual(code, 0, output)
        saved = pc.read_env_file(path)
        self.assertNotIn("MAX_RUNNING_REQUESTS", saved)
        plan = pc.build_plan(
            "native",
            pc.load_config("native", path, {}, self.repo),
            {"MAX_RUNNING_REQUESTS": "8"},
            repo_root=self.repo,
        )
        self.assertEqual(plan.env["MAX_RUNNING_REQUESTS"], "8")
        self.assertEqual(plan.origins["MAX_RUNNING_REQUESTS"], "inherited environment")

    def test_invalid_proposal_is_not_saved_and_is_not_reported_ready(self):
        existing = (
            f"{pc.PROFILE_KEY}=next\n" "TARGET_MODEL=/definitely-missing-penny-model\n"
        )
        # The validation gate is a numbered menu; picking the cancel row
        # (Enter keeps it) leaves the file byte-for-byte untouched.
        code, output, path = self.run_setup(
            ["next"] + self.basics("") + ["n", ""], existing=existing
        )
        self.assertEqual(code, 3, output)
        self.assertTrue(path.exists())
        self.assertEqual(path.read_text(), existing)
        self.assertIn("Not ready to save", output)
        self.assertIn("/definitely-missing-penny-model", output)
        self.assertIn("[1] re-enter TARGET_MODEL", output)
        self.assertIn("[2] save despite these errors", output)
        self.assertIn("[3] cancel; nothing is written", output)
        self.assertNotIn("Saved ", output)
        self.assertNotIn("Next command:", output)

    def test_invalid_proposal_can_be_corrected_in_session(self):
        existing = (
            f"{pc.PROFILE_KEY}=next\n" "TARGET_MODEL=/definitely-missing-penny-model\n"
        )
        code, output, path = self.run_setup(
            ["next"]
            + self.basics("")
            + ["n", "1", str(self.next_model), "y"],  # menu row: re-enter TARGET_MODEL
            existing=existing,
        )
        self.assertEqual(code, 0, output)
        self.assertEqual(pc.read_env_file(path)["TARGET_MODEL"], str(self.next_model))

    def test_invalid_proposal_can_be_saved_anyway_after_warning(self):
        code, output, path = self.run_setup(
            ["next"] + self.basics("/definitely-missing-penny-model") + ["n", "2", "y"]
        )  # row 2 = save anyway
        self.assertEqual(code, 0, output)
        self.assertIn("Saving despite the errors", output)
        self.assertIn("ERROR", output)  # still visible, never claimed ready

    # --- the two-GPU preflight, interactive side ---------------------------

    def tp2_one_device_file(self) -> str:
        return (
            f"{pc.PROFILE_KEY}=next\n"
            f"TARGET_MODEL={pc.quote_value(str(self.next_model))}\n"
            f"CACHE_BASE={pc.quote_value(str(self.cache))}\n"
            f"NIXL_STORAGE_BASE={pc.quote_value(str(self.nixl))}\n"
            "GPU=0\nTP_SIZE=2\n"
        )

    def test_tp2_on_one_device_is_repaired_in_the_same_field(self):
        # The wizard never calls a one-card file ready for two ranks, and the
        # correction it offers is the existing question: the ordered pair typed
        # there is what the native launcher exports and the recipe launches.
        code, output, path = self.run_setup(
            [""] + self.basics("") + ["n", "1", "0,1", "y"],
            existing=self.tp2_one_device_file(),
        )
        self.assertEqual(code, 0, output)
        self.assertIn("Not ready to save", output)
        self.assertIn(
            "TP_SIZE=2 needs 2 distinct GPU device(s), but GPU=0 names 1", output
        )
        self.assertIn("[1] re-enter GPU", output)
        saved = pc.read_env_file(path)
        self.assertEqual(saved["GPU"], "0,1")
        self.assertEqual(saved["TP_SIZE"], "2")
        reloaded = pc.load_config("native", path, {}, self.repo)
        self.assertEqual(pc.build_plan("native", reloaded, {}, self.repo).errors, [])

    def test_container_tp2_on_one_device_writes_no_launcher(self):
        # The generated launch is the file this wizard would create, so a
        # topology the container cannot start on stops the save: no run.sh, no
        # settings file, no 'Start it with' line, and no save-anyway row.
        host_root = self.base / "host models"
        host_root.mkdir()
        (self.base / "cache").mkdir(exist_ok=True)
        (self.base / "nixl").mkdir(exist_ok=True)
        default_target = pc.CONTAINER_DEFAULT_TARGET["next"].removeprefix("/models/")
        (host_root / default_target).mkdir(parents=True)
        launch = self.base / "launch out"
        existing = "\n".join(
            (
                f"{pc.PROFILE_KEY}=next",
                f"HOST_MODELS_ROOT={host_root}",
                f"HOST_CACHE_BASE={self.base / 'cache'}",
                f"HOST_NIXL_STORAGE_BASE={self.base / 'nixl'}",
                f"LAUNCH_DIR={launch}",
                "NVIDIA_GPU=0",
                "TP_SIZE=2",
            )
        )
        self.config_path.write_text(existing + "\n")
        names = [n for n in ps.ordered_names("container") if n != "DRAFT_MODEL"]
        out = io.StringIO()
        code = ps.run_session(
            "container",
            self.config_path,
            {},
            ps.Prompt(
                stdin=io.StringIO(
                    "\n".join(["1"] + [""] * len(names) + ["n", "2"]) + "\n"
                ),
                stdout=out,
            ),
            self.repo,
            home=self.base / "isolated-home",
        )
        output = out.getvalue()
        self.assertEqual(code, 3, output)
        self.assertIn(
            "TP_SIZE=2 needs 2 distinct GPU device(s), but NVIDIA_GPU=0 names 1",
            output,
        )
        self.assertIn("[1] re-enter NVIDIA_GPU", output)
        self.assertNotIn("save despite these errors", output)
        self.assertNotIn("Start it with", output)
        self.assertFalse((launch / "run.sh").exists())
        self.assertEqual(list(self.base.glob("pennyroyal-*.env")), [])
        self.assertEqual(self.config_path.read_text(), existing + "\n")

    def test_a_container_save_freezes_the_topology_it_wrote(self):
        # The generated startup file carries TP_SIZE for the folder's whole life,
        # so the settings it was generated from say the same thing: a later shell
        # that exports nothing still reads the two ranks this folder launches,
        # and the packed scales a save inherited stay the save's answer.
        host_root = self.base / "host models"
        host_root.mkdir()
        (self.base / "cache").mkdir(exist_ok=True)
        (self.base / "nixl").mkdir(exist_ok=True)
        default_target = pc.CONTAINER_DEFAULT_TARGET["next"].removeprefix("/models/")
        (host_root / default_target).mkdir(parents=True)
        names = [n for n in ps.ordered_names("container") if n != "DRAFT_MODEL"]
        given = {
            "HOST_MODELS_ROOT": str(host_root),
            "HOST_CACHE_BASE": str(self.base / "cache"),
            "HOST_NIXL_STORAGE_BASE": str(self.base / "nixl"),
            "NVIDIA_GPU": "0,1",
        }
        environ = {
            "TP_SIZE": "2",
            "PENNY_MOE_RUNNER_BACKEND": "flashinfer_sm12x_nvfp4",
        }
        answers = ["1"] + [given.get(n, "") for n in names] + ["", ""]
        out = io.StringIO()
        code = ps.run_session(
            "container",
            self.config_path,
            environ,
            ps.Prompt(stdin=io.StringIO("\n".join(answers) + "\n"), stdout=out),
            self.repo,
            home=self.base / "isolated-home",
        )
        output = out.getvalue()
        self.assertEqual(code, 0, output)
        settings = saved_settings(output)
        saved = pc.read_env_file(settings)
        self.assertEqual(saved["TP_SIZE"], "2")
        self.assertEqual(saved["PENNY_MOE_RUNNER_BACKEND"], "flashinfer_sm12x_nvfp4")
        shutil.rmtree(Path(saved["LAUNCH_DIR"]), ignore_errors=True)
        # A clean shell -- no TP_SIZE, a later packed export, and the generated
        # folder gone -- still reads the two ranks and the default scales the
        # save actually wrote.
        plan = pc.build_plan(
            "container",
            pc.load_config(
                "container",
                settings,
                {"PENNY_MOE_RUNNER_BACKEND": pc.PACKED_MOE_RUNNER},
                self.repo,
            ),
            {"PENNY_MOE_RUNNER_BACKEND": pc.PACKED_MOE_RUNNER},
            repo_root=self.repo,
        )
        self.assertEqual(plan.errors, [])
        self.assertEqual(plan.env["TP_SIZE"], "2")
        self.assertEqual(plan.argv[plan.argv.index("--gpu") + 1], "0,1")

    def container_wizard_setup(self) -> dict[str, str]:
        """Host directories and the profile's default target, as a real .env would."""
        host_root = self.base / "host models"
        host_root.mkdir()
        (self.base / "cache").mkdir(exist_ok=True)
        (self.base / "nixl").mkdir(exist_ok=True)
        default_target = pc.CONTAINER_DEFAULT_TARGET["next"].removeprefix("/models/")
        (host_root / default_target).mkdir(parents=True)
        return {
            "HOST_MODELS_ROOT": str(host_root),
            "HOST_CACHE_BASE": str(self.base / "cache"),
            "HOST_NIXL_STORAGE_BASE": str(self.base / "nixl"),
        }

    def run_container_wizard(
        self,
        config_path: Path,
        given: dict[str, str],
        environ: dict[str, str] | None = None,
        tail: tuple[str, ...] = ("n", "y"),
    ) -> tuple[int, str]:
        """One ordinary ./configure-penny --container session, answered by position.

        The tail is the advanced gate and then the save (or, on a proposal that
        cannot launch, the fix menu): the tests below pick the row they mean.
        """
        names = [n for n in ps.ordered_names("container") if n != "DRAFT_MODEL"]
        answers = ["1"] + [given.get(name, "") for name in names] + list(tail)
        out = io.StringIO()
        code = ps.run_session(
            "container",
            config_path,
            dict(environ or {}),
            ps.Prompt(stdin=io.StringIO("\n".join(answers) + "\n"), stdout=out),
            self.repo,
            home=self.base / "isolated-home",
        )
        return code, out.getvalue()

    def test_resave_keeps_an_explicit_scale_selector_once(self):
        given = self.container_wizard_setup()
        key = pc.MOE_RUNNER_KEY
        selector = "flashinfer_sm12x_nvfp4"
        code, output = self.run_container_wizard(
            self.base / "first.env",
            {**given, "NVIDIA_GPU": "0,1"},
            {"TP_SIZE": "2", key: selector},
        )
        self.assertEqual(code, 0, output)
        first = saved_settings(output)
        code, output = self.run_container_wizard(first, {}, {key: pc.PACKED_MOE_RUNNER})
        self.assertEqual(code, 0, output)
        second = saved_settings(output)
        self.assertNotEqual(second, first)
        saved = pc.read_env_file(second)
        self.assertEqual(saved[key], selector)
        run_sh = Path(saved["LAUNCH_DIR"]) / "run.sh"
        self.assertEqual(run_sh.read_text().count(f"  -e {key}={selector}\n"), 1)

    def test_invalid_inherited_rank_can_be_repaired_before_save(self):
        given = self.container_wizard_setup()
        code, output = self.run_container_wizard(
            self.base / "first.env",
            {**given, "NVIDIA_GPU": "0,1"},
            {"TP_SIZE": "01"},
            tail=("n", "1", "2", "y"),
        )
        self.assertEqual(code, 0, output)
        self.assertIn("re-enter TP_SIZE", output)
        self.assertEqual(pc.read_env_file(saved_settings(output))["TP_SIZE"], "2")

    def test_a_resave_is_validated_on_its_own_answers_not_the_old_folder(self):
        # Review 3's repro: generate at TP2 on a pair, rerun the wizard against
        # the settings that save wrote, keep two ranks and select one GPU. The
        # old folder's frozen pair must not answer for the new proposal: it is
        # about to be left behind, and the launcher it would write cannot start.
        given = self.container_wizard_setup()
        first = self.base / "first.env"
        code, output = self.run_container_wizard(
            first, {**given, "NVIDIA_GPU": "0,1"}, {"TP_SIZE": "2"}
        )
        self.assertEqual(code, 0, output)
        settings = saved_settings(output)
        folder = Path(pc.read_env_file(settings)["LAUNCH_DIR"])
        self.assertIn("GPU=0,1", (folder / "run.sh").read_text())

        code, output = self.run_container_wizard(
            settings, {"NVIDIA_GPU": "0"}, tail=("n", "2")  # decline advanced, cancel
        )
        self.assertEqual(code, 3, output)
        self.assertIn("TP_SIZE=2 needs 2 distinct GPU device(s)", output)
        self.assertIn("[1] re-enter NVIDIA_GPU", output)
        self.assertNotIn("save despite these errors", output)
        self.assertNotIn("Start it with", output)
        # Nothing of this save exists: no new settings file, no second generated
        # folder, and the folder that still works is untouched.
        self.assertEqual(
            sorted(path.name for path in self.base.glob("*.env")), [settings.name]
        )
        generated = (self.base / "isolated-home").glob("pennyroyal-container*")
        folders = sorted(path.name for path in generated)
        self.assertEqual(folders, [folder.name])
        self.assertIn("GPU=0,1", (folder / "run.sh").read_text())

        # Repairing it to a real pair saves, and the fresh folder passes its own
        # CLI check in a shell that exports nothing.
        code, output = self.run_container_wizard(settings, {"NVIDIA_GPU": "0,1"})
        self.assertEqual(code, 0, output)
        again = saved_settings(output)
        fresh = Path(pc.read_env_file(again)["LAUNCH_DIR"])
        self.assertNotEqual(fresh, folder)
        self.assertEqual(
            sorted(
                path.name
                for path in (self.base / "isolated-home").glob("pennyroyal-container*")
            ),
            sorted([folder.name, fresh.name]),
        )
        self.assertIn("GPU=0,1", (fresh / "run.sh").read_text())
        startup = fresh / "config" / "start-flash-next-frspec.sh"
        self.assertIn("\nTP_SIZE=2\n", startup.read_text())
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            exit_code = pc.main(
                ["--mode", "container", "--config", str(again), "--check"]
            )
        self.assertEqual(exit_code, 0, out.getvalue())
        self.assertIn("Start it with", output)

    def test_a_stale_packed_selector_is_reported_with_its_own_file_and_row(self):
        # Keeping TP2 means clearing the packed request, and the wizard has no
        # question for that key: the error names the file the line is saved in,
        # and the only rows here are the TP_SIZE repair and the cancel.
        existing = self.tp2_one_device_file().replace("GPU=0\n", "GPU=0,1\n") + (
            f"PENNY_MOE_RUNNER_BACKEND={pc.PACKED_MOE_RUNNER}\n"
        )
        answers = self.basics("")
        answers[6] = "0,1"  # the two cards are there; only the scales are wrong
        code, output, path = self.run_setup(
            [""] + answers + ["n", "2"], existing=existing
        )
        self.assertEqual(code, 3, output)
        self.assertIn("packed scales are single-rank", output)
        self.assertIn(str(self.config_path), output)
        self.assertIn("delete or blank that line", output)
        self.assertIn("[1] re-enter TP_SIZE", output)
        self.assertNotIn("save despite these errors", output)
        self.assertEqual(self.config_path.read_text(), existing)

    def test_tp2_on_one_device_cannot_be_saved_anyway(self):
        # A deterministic topology error is not a maybe: the only rows offered
        # are the repair and the cancel, and the cancel leaves every file as it
        # was. (An unrelated invalid setting keeps its 'save anyway' row, above.)
        existing = self.tp2_one_device_file()
        code, output, path = self.run_setup(
            [""] + self.basics("") + ["n", "2"], existing=existing
        )
        self.assertEqual(code, 3, output)
        self.assertIn("Not saveable as-is", output)
        self.assertNotIn("save despite these errors", output)
        self.assertEqual(self.config_path.read_text(), existing)
        self.assertEqual(list(self.base.glob("pennyroyal-*.env")), [])

    def test_normal_setup_omits_the_installation_plumbing_questions(self):
        # A first run asks about models, caches, and the GPU only: the sglang
        # and python programs, the image, the runtime identity, the NIXL
        # prefix, and the compile jobs wait for the advanced section.
        code, output, path = self.run_setup(
            ["next"] + self.basics(str(self.next_model)) + ["n", "y"]
        )
        self.assertEqual(code, 0, output)
        for absent in (
            "SGLANG_EXE",
            "PYTHON",
            "PENNYROYAL_IMAGE",
            "USER_ID",
            "GROUP_ID",
            "NIXL_PREFIX",
            "PENNY_BUILD_JOBS",
        ):
            self.assertNotIn(absent, output.split("Review")[0])
        self.assertIn("Where your Pennyroyal folder is", output)
        self.assertIn("Your Python environment folder", output)
        saved = pc.read_env_file(path)
        self.assertNotIn("SGLANG_EXE", saved)

    def test_labels_keep_ram_gigabytes_disk_gibibytes_and_compiled_cache_apart(self):
        # Three different 'caches' exist and the wizard never calls them the
        # same thing: the RAM (HiCache) tier is decimal GB (1e9 bytes), the
        # NIXL budget is a GiB disk cap whose 0 means unlimited, and the
        # compiled-cache folder is neither.
        code, output, path = self.run_setup(
            ["next"] + self.basics(str(self.next_model)) + ["n", "y"]
        )
        self.assertEqual(code, 0, output)
        # The configurator says what it is: an early BETA, not a finished UI.
        self.assertIn("Pennyroyal setup (BETA)", output)
        self.assertIn("separate from the PLE embedding table", output)
        asked = output.split("Review")[0]
        ram = asked.split("RAM (HiCache) cache size in GB")[1].split("\n")[0]
        self.assertIn("1e9 bytes, not GiB", asked)
        self.assertIn("blank = the recipe's default", ram)
        self.assertIn("Disk budget for the persistent NIXL cache, in GiB", asked)
        self.assertIn("0 = unlimited budget, not an off switch", asked)
        self.assertIn("Folder for the compiled and runtime caches", asked)
        self.assertIn("not the RAM model cache", asked)
        self.assertIn("separate from the PLE embedding table", asked)

    def test_the_image_cache_pair_is_asked_kept_and_can_be_cleared(self):
        # Two default-off settings, asked in the advanced section. An answer is
        # saved like any other and the plan says what it selects; Enter keeps what
        # is already saved, so `none` (or `off`) is the usable way back to off: it
        # writes the explicit blank that suppresses an inherited value instead of
        # leaving the key unsaid. A budget that is not a number is re-asked.
        advanced = [
            "",  # PLE placement menu: Enter keeps ram
            "/ple-unused",  # snapshot path (free text, never empty)
            "",  # WSL2 host memory
            # Padding is refused and asked again, because the trimmed path is not
            # the directory that was typed; the spaces *inside* the answer stay.
            " /dev/shm/mm cache ",
            "/dev/shm/mm cache",
            " 512 ",  # the same rule for the budget
            "many",  # a junk budget is re-asked...
            "512",  # ...and this one is the answer
            "",  # forward tools
            "",  # MTP width policy: the qualified tiered
            "",
            "",
            "",  # capacity, slots, KV cap: recipe defaults
            "",  # Grafana Live: blank destination, no token file question
            "",
            "",  # TP ranks and build jobs: recipe defaults
            "/opt/nixl",
            str(self.venv / "bin" / "sglang"),
            str(self.venv / "bin" / "python"),
        ]
        existing = (
            f"{pc.PROFILE_KEY}=next\n"
            f"TARGET_MODEL={pc.quote_value(str(self.next_model))}\n"
            f"CACHE_BASE={pc.quote_value(str(self.cache))}\n"
            f"NIXL_STORAGE_BASE={pc.quote_value(str(self.nixl))}\n"
            f"{pc.MM_CACHE_DIR_KEY}={pc.quote_value('/dev/shm/mm cache')}\n"
            f"{pc.MM_CACHE_SIZE_KEY}=512\n"
        )
        code, output, path = self.run_setup(
            [""] + self.basics("") + ["y"] + advanced + ["y"], existing=existing
        )
        self.assertEqual(code, 0, output)
        self.assertIn(
            "must be a whole number of MiB (1 MiB = 1048576 bytes), got 'many'", output
        )
        # Both padded answers were refused by name rather than trimmed into validity.
        self.assertEqual(output.count(pc.SPACE_RULE), 2)
        saved = pc.read_env_file(path)
        self.assertEqual(saved[pc.MM_CACHE_DIR_KEY], "/dev/shm/mm cache")
        self.assertEqual(saved[pc.MM_CACHE_SIZE_KEY], "512")
        plan = pc.build_plan(
            "native",
            pc.load_config("native", path, {}, self.repo),
            {},
            repo_root=self.repo,
        )
        self.assertEqual(plan.errors, [])
        line = next(line for line in plan.summary if "preprocessing cache" in line)
        self.assertTrue(
            line.startswith(
                "image preprocessing cache: shared at '/dev/shm/mm cache' with a "
                "512 MiB budget (1 MiB = 1024*1024 bytes"
            ),
            line,
        )
        self.assertIn("a different number needs a fresh directory", line)

        # Enter keeps a saved pair, so the clear word is the only way back; the
        # explicit blank it saves has to beat a value the caller's shell carries.
        code, output, path = self.run_setup(
            [""]
            + self.basics("")
            + ["y"]
            + [advanced[0], advanced[1], advanced[2], "none", "off"]
            + advanced[7:]
            + ["y"],
            existing=existing,
            config_path=self.base / "cache-cleared.env",
        )
        self.assertEqual(code, 0, output)
        saved = pc.read_env_file(path)
        self.assertEqual(saved[pc.MM_CACHE_DIR_KEY], "")
        self.assertEqual(saved[pc.MM_CACHE_SIZE_KEY], "")
        ambient = {
            pc.MM_CACHE_DIR_KEY: "/cache/from-the-shell",
            pc.MM_CACHE_SIZE_KEY: "2048",
        }
        cleared = pc.build_plan(
            "native",
            pc.load_config("native", path, ambient, self.repo),
            ambient,
            repo_root=self.repo,
        )
        self.assertEqual(cleared.errors, [])
        self.assertEqual(cleared.env[pc.MM_CACHE_DIR_KEY], "")
        self.assertIn("image preprocessing cache: off", "\n".join(cleared.summary))

    def run_labeled_setup(
        self,
        answers: dict[str, str],
        existing: str | None = None,
        environ: dict[str, str] | None = None,
        config_path: Path | None = None,
    ) -> tuple[int, str, Path]:
        """One native session answered by the question printed, not by position.

        The Grafana Live token path is only asked once a destination has been
        named, so how many questions this session asks depends on the answer to
        an earlier one; a positional answer list cannot describe it. Anything not
        named here keeps the default the wizard offers, so the three values with
        no default of their own are named, plus whatever a given test is probing.
        """
        path = config_path or self.config_path
        if existing is not None:
            path.write_text(existing)
        given = {
            "Your Python environment folder (the one with bin/sglang)": str(self.venv),
            "Downloaded target model directory": str(self.next_model),
            "Folder for the compiled and runtime caches": str(self.cache),
            "Folder for the persistent NIXL cache on disk": str(self.nixl),
            "Prepared NVMe PLE snapshot directory": "/ple-unused",
            "Expert: where NIXL is installed": "/opt/nixl",
            "Expert: the exact sglang program to run": str(
                self.venv / "bin" / "sglang"
            ),
            "Expert: the exact python program to run": str(
                self.venv / "bin" / "python"
            ),
            "Configure the advanced section": "yes",
            **answers,
        }
        stream = io.StringIO()
        code = ps.run_session(
            "native",
            path,
            dict(environ or {}),
            ps.Prompt(stdin=AnswersByLabel(stream, given), stdout=stream),
            self.repo,
            home=self.base / "isolated-home",
        )
        output = stream.getvalue()
        return code, output, saved_settings(output) if code == 0 else path

    def test_grafana_live_waits_for_the_advanced_section_and_saves_the_pair(self):
        # A normal first run is not asked about monitoring: the pair lives in the
        # advanced section, and declining it neither asks about it nor writes it.
        code, output, path = self.run_labeled_setup(
            {"Configure the advanced section": "no"}
        )
        self.assertEqual(code, 0, output)
        self.assertNotIn("Grafana Live push URL", output)
        saved = pc.read_env_file(path)
        for name in pc.GRAFANA_LIVE_KEYS:
            self.assertNotIn(name, saved)

        url = "wss://grafana.example.org/api/live/push/pennyroyal"
        token_file = "/run/secrets/grafana-live.token"
        code, output, path = self.run_labeled_setup(
            {
                "Grafana Live push URL": url,
                "Grafana Live token file path": token_file,
            }
        )
        self.assertEqual(code, 0, output)
        saved = pc.read_env_file(path)
        self.assertEqual(saved[pc.GRAFANA_LIVE_URL_KEY], url)
        self.assertEqual(saved[pc.GRAFANA_LIVE_TOKEN_FILE_KEY], token_file)
        plan = pc.build_plan(
            "native",
            pc.load_config("native", path, {}, self.repo),
            {},
            repo_root=self.repo,
        )
        self.assertEqual(plan.errors, [])
        self.assertIn(
            f"Grafana Live: configured to push to {url}", "\n".join(plan.summary)
        )
        # Enter keeps a saved pair, so a rerun that answers nothing writes the
        # same two lines instead of quietly dropping the destination.
        code, output, path = self.run_labeled_setup(
            {},
            existing=(
                f"{pc.PROFILE_KEY}=next\n"
                f"TARGET_MODEL={pc.quote_value(str(self.next_model))}\n"
                f"CACHE_BASE={pc.quote_value(str(self.cache))}\n"
                f"NIXL_STORAGE_BASE={pc.quote_value(str(self.nixl))}\n"
                f"{pc.GRAFANA_LIVE_URL_KEY}={url}\n"
                f"{pc.GRAFANA_LIVE_TOKEN_FILE_KEY}={token_file}\n"
            ),
            config_path=self.base / "live-kept.env",
        )
        self.assertEqual(code, 0, output)
        kept = pc.read_env_file(path)
        self.assertEqual(kept[pc.GRAFANA_LIVE_URL_KEY], url)
        self.assertEqual(kept[pc.GRAFANA_LIVE_TOKEN_FILE_KEY], token_file)

    def test_no_token_path_question_without_a_destination(self):
        # Live is off, so the credential has nothing to name: the second question
        # is never asked, and nothing about the pair reaches the file.
        code, output, path = self.run_labeled_setup({})
        self.assertEqual(code, 0, output)
        self.assertIn("Grafana Live push URL", output)
        self.assertNotIn("Grafana Live token file path", output)
        saved = pc.read_env_file(path)
        for name in pc.GRAFANA_LIVE_KEYS:
            self.assertNotIn(name, saved)

    def test_clearing_the_live_pair_beats_a_shell_that_still_carries_it(self):
        # Enter keeps a saved answer, so `none` is the usable way back to off, and
        # the explicit blank it writes has to beat the pair the caller's shell
        # exports for a launch that was never asked to push anywhere.
        url = "wss://grafana.example.org/api/live/push/pennyroyal"
        token_file = "/run/secrets/grafana-live.token"
        ambient = {
            pc.GRAFANA_LIVE_URL_KEY: url,
            pc.GRAFANA_LIVE_TOKEN_FILE_KEY: token_file,
        }
        code, output, path = self.run_labeled_setup(
            {"Grafana Live push URL": "none"},
            existing=(
                f"{pc.PROFILE_KEY}=next\n"
                f"TARGET_MODEL={pc.quote_value(str(self.next_model))}\n"
                f"CACHE_BASE={pc.quote_value(str(self.cache))}\n"
                f"NIXL_STORAGE_BASE={pc.quote_value(str(self.nixl))}\n"
                f"{pc.GRAFANA_LIVE_URL_KEY}={url}\n"
                f"{pc.GRAFANA_LIVE_TOKEN_FILE_KEY}={token_file}\n"
            ),
            environ=ambient,
            config_path=self.base / "live-cleared.env",
        )
        self.assertEqual(code, 0, output)
        # One word at the destination turns the pair off, and the credential goes
        # with it without asking: both halves are written as the explicit blanks
        # that beat the shell, rather than left unsaid for it to answer.
        self.assertIn("Grafana Live push URL", output)
        self.assertNotIn("Grafana Live token file path", output)
        saved = pc.read_env_file(path)
        self.assertEqual(saved[pc.GRAFANA_LIVE_URL_KEY], "")
        self.assertEqual(saved[pc.GRAFANA_LIVE_TOKEN_FILE_KEY], "")
        plan = pc.build_plan(
            "native",
            pc.load_config("native", path, ambient, self.repo),
            ambient,
            repo_root=self.repo,
        )
        self.assertEqual(plan.errors, [])
        self.assertEqual(plan.env[pc.GRAFANA_LIVE_URL_KEY], "")
        self.assertEqual(plan.env[pc.GRAFANA_LIVE_TOKEN_FILE_KEY], "")
        self.assertIn("Grafana Live: off", "\n".join(plan.summary))

    def test_a_destination_without_a_token_file_stops_the_save_by_name(self):
        # Half a pair is not written on a maybe: the wizard names the missing
        # setting and the menu row that repairs it, and cancelling the menu leaves
        # no file behind at all.
        url = "wss://grafana.example.org/api/live/push/pennyroyal"
        code, output, path = self.run_labeled_setup(
            {
                "Grafana Live push URL": url,
                "Fix one setting, save anyway, or cancel": "c",
            },
            config_path=self.base / "live-half.env",
        )
        self.assertEqual(code, 3, output)
        self.assertIn(
            f"{pc.GRAFANA_LIVE_URL_KEY} needs {pc.GRAFANA_LIVE_TOKEN_FILE_KEY}", output
        )
        self.assertIn(f"re-enter {pc.GRAFANA_LIVE_TOKEN_FILE_KEY}", output)
        # Not a thing to save anyway: the folder this writes would be one that
        # fails at the first push, so the wizard repairs it or writes nothing.
        self.assertIn("Not saveable as-is", output)
        self.assertNotIn("save despite these errors", output)
        self.assertFalse(path.exists())

    def test_a_refused_live_answer_is_never_printed_back(self):
        # The wizard refuses a bad Live answer without repeating it, because the
        # likely bad answer is the secret itself: the review listing, the refusal
        # line and the written file all stay free of what was typed. Positional
        # answers here, because a re-ask has to be answered with something else.
        secret = "SENTINELtypedanswer"
        advanced = [
            "",  # PLE placement menu: Enter keeps ram
            "/ple-unused",  # the snapshot path it asks for next
            "",  # WSL2 host memory
            "",  # image cache directory: blank leaves it off
            "",  # image cache budget: blank keeps the runtime's own default
            "",  # forward tools
            "",  # MTP width policy: the qualified tiered
            "",
            "",
            "",  # capacity, slots, KV cap: recipe defaults
            f"wss://user:{secret}@host/api/live/push/pennyroyal",  # refused
            "wss://grafana.example.org/api/live/push/pennyroyal",  # the answer
            secret,  # a pasted token where the path belongs: refused
            "/run/secrets/grafana-live.token",  # the answer
            "",
            "",  # TP ranks and build jobs: recipe defaults
            "/opt/nixl",
            str(self.venv / "bin" / "sglang"),
            str(self.venv / "bin" / "python"),
        ]
        code, output, path = self.run_setup(
            ["next"] + self.basics(str(self.next_model)) + ["y"] + advanced + ["y"]
        )
        self.assertEqual(code, 0, output)
        self.assertIn("PENNY_GRAFANA_LIVE_URL must be a ws://", output)
        self.assertIn(
            "PENNY_GRAFANA_LIVE_TOKEN_FILE must be the absolute path", output
        )
        self.assertNotIn(secret, output)
        saved = pc.read_env_file(path)
        self.assertEqual(
            saved[pc.GRAFANA_LIVE_URL_KEY],
            "wss://grafana.example.org/api/live/push/pennyroyal",
        )
        self.assertEqual(
            saved[pc.GRAFANA_LIVE_TOKEN_FILE_KEY], "/run/secrets/grafana-live.token"
        )
        self.assertNotIn(secret, path.read_text())

    def test_a_shell_value_the_plan_refused_is_not_offered_back_as_a_default(self):
        # The repair menu re-asks with the current value as the default, and the
        # current value may have come from the caller's shell, unvalidated, and may
        # BE the secret: a refused one is not offered, and not printed. The refusal
        # says which source it came from instead.
        secret = "SENTINELinherited"
        url = "wss://grafana.example.org/api/live/push/pennyroyal"
        code, output, path = self.run_labeled_setup(
            {"Fix one setting, save anyway, or cancel": "c"},
            existing=(
                f"{pc.PROFILE_KEY}=next\n"
                f"TARGET_MODEL={pc.quote_value(str(self.next_model))}\n"
                f"CACHE_BASE={pc.quote_value(str(self.cache))}\n"
                f"NIXL_STORAGE_BASE={pc.quote_value(str(self.nixl))}\n"
                f"{pc.GRAFANA_LIVE_URL_KEY}={url}\n"
            ),
            environ={pc.GRAFANA_LIVE_TOKEN_FILE_KEY: secret},
            config_path=self.base / "live-inherited.env",
        )
        self.assertEqual(code, 3, output)
        self.assertIn(
            f"inherited environment: {pc.GRAFANA_LIVE_TOKEN_FILE_KEY}", output
        )
        self.assertNotIn(secret, output)
        # And nothing was written: the file that came in is the file still there.
        self.assertIn("nothing was written", output)
        self.assertIn(f"{pc.GRAFANA_LIVE_URL_KEY}={url}", path.read_text())

    def test_a_hand_edited_live_pair_is_refused_at_the_read(self):
        # The saved file is the one input the wizard reads before it decides what
        # to ask, and it copies an unanswered question straight from there into the
        # review listing. An operator who edited in a URL with the credential in
        # it, and pasted the token where the path belongs, has to be refused at the
        # read — with neither value printed, in either section, and nothing written
        # to the file they trusted.
        secret = "SENTINELhandedited"
        head = (
            f"{pc.PROFILE_KEY}=next\n"
            f"TARGET_MODEL={pc.quote_value(str(self.next_model))}\n"
            f"VENV_PATH={pc.quote_value(str(self.venv))}\n"
            f"CACHE_BASE={pc.quote_value(str(self.cache))}\n"
            f"NIXL_STORAGE_BASE={pc.quote_value(str(self.nixl))}\n"
        )
        bad_pair = head + (
            f"{pc.GRAFANA_LIVE_URL_KEY}=wss://user:{secret}@host/api/live/push/x\n"
            f"{pc.GRAFANA_LIVE_TOKEN_FILE_KEY}={secret}\n"
        )
        bad_token = head + (
            "wss://host/api/live/push/x\n".replace(
                "wss://host", f"{pc.GRAFANA_LIVE_URL_KEY}=wss://host"
            )
            + f"{pc.GRAFANA_LIVE_TOKEN_FILE_KEY}={secret}\n"
        )
        for advanced, existing, named in (
            ("no", bad_pair, pc.GRAFANA_LIVE_URL_KEY),
            ("yes", bad_pair, pc.GRAFANA_LIVE_URL_KEY),
            ("no", bad_token, pc.GRAFANA_LIVE_TOKEN_FILE_KEY),
        ):
            with self.subTest(advanced=advanced, key=named):
                code, output, path = self.run_labeled_setup(
                    {"Configure the advanced section": advanced},
                    existing=existing,
                    config_path=self.base / f"live-edited-{advanced}-{named}.env",
                )
                self.assertEqual(code, 2, output)
                # Named, by the setting and by where the value came from, and the
                # value itself nowhere; the wizard stops before the review listing
                # rather than printing the secret it cannot use.
                self.assertIn("the saved file", output)
                self.assertIn(f"{named} must be", output)
                self.assertNotIn(secret, output)
                self.assertNotIn("Review", output)
                self.assertEqual(path.read_text(), existing)

    def test_the_repair_menu_clears_the_credential_with_the_destination(self):
        # The refusal this save is offered over came out of the caller's shell, so
        # the pair cannot be completed here and 'save anyway' cannot approve it.
        # Clearing the destination at the repair menu has to clear the inherited
        # path with it, the way the same word does at the question itself, or the
        # save that means 'off' is refused by the value it is trying to drop.
        secret = "SENTINELinheritedpath"
        url = "wss://grafana.example.org/api/live/push/pennyroyal"
        existing = (
            f"{pc.PROFILE_KEY}=next\n"
            f"TARGET_MODEL={pc.quote_value(str(self.next_model))}\n"
            f"VENV_PATH={pc.quote_value(str(self.venv))}\n"
            f"CACHE_BASE={pc.quote_value(str(self.cache))}\n"
            f"NIXL_STORAGE_BASE={pc.quote_value(str(self.nixl))}\n"
            f"{pc.GRAFANA_LIVE_URL_KEY}={url}\n"
        )
        advanced = [
            "",  # PLE placement menu: Enter keeps ram
            "/ple-unused",  # the snapshot path it asks for next
            "",  # WSL2 host memory
            "",  # image cache directory: blank leaves it off
            "",  # image cache budget: blank keeps the runtime's own default
            "",  # forward tools
            "",  # MTP width policy: the qualified tiered
            "",
            "",
            "",  # capacity, slots, KV cap: recipe defaults
            "",  # Grafana Live destination: Enter keeps the saved URL
            "",  # Grafana Live token file: blank, the shell has one
            "",
            "",  # TP ranks and build jobs: recipe defaults
            "/opt/nixl",
            str(self.venv / "bin" / "sglang"),
            str(self.venv / "bin" / "python"),
        ]
        code, output, path = self.run_setup(
            [""]
            + self.basics(str(self.next_model))
            + ["y"]
            + advanced
            # The menu names both halves; this row re-enters the destination, and
            # the word on it clears the pair. Then the ordinary save gate.
            + ["PENNY_GRAFANA_LIVE_URL", "none", "y"],
            existing=existing,
            environ={pc.GRAFANA_LIVE_TOKEN_FILE_KEY: secret},
            config_path=self.base / "live-repair-cleared.env",
        )
        self.assertEqual(code, 0, output)
        self.assertIn("Not saveable as-is", output)
        self.assertNotIn("save despite these errors", output)
        self.assertNotIn(secret, output)
        saved = pc.read_env_file(path)
        self.assertEqual(saved[pc.GRAFANA_LIVE_URL_KEY], "")
        self.assertEqual(saved[pc.GRAFANA_LIVE_TOKEN_FILE_KEY], "")
        self.assertNotIn(secret, path.read_text())

    def test_an_untouched_live_pair_stays_unsaid_and_keeps_inheriting(self):
        # Enter on an optional answer that was never saved is not a decision, so
        # nothing is written and the exported pair keeps meaning what the
        # documented precedence says it means. The container save still forwards
        # what it saw, into the folder that has to start without this file.
        url = "wss://grafana.example.org/api/live/push/pennyroyal"
        token_file = "/run/secrets/grafana-live.token"
        ambient = {
            pc.GRAFANA_LIVE_URL_KEY: url,
            pc.GRAFANA_LIVE_TOKEN_FILE_KEY: token_file,
        }
        code, output, path = self.run_labeled_setup({}, environ=ambient)
        self.assertEqual(code, 0, output)
        saved = pc.read_env_file(path)
        for name in pc.GRAFANA_LIVE_KEYS:
            self.assertNotIn(name, saved)
        plan = pc.build_plan(
            "native",
            pc.load_config("native", path, ambient, self.repo),
            ambient,
            repo_root=self.repo,
        )
        self.assertEqual(plan.env[pc.GRAFANA_LIVE_URL_KEY], url)

        for advanced in (None, self.container_advanced({})):
            code, output, launch_dir, _ = self.run_container_setup(
                environ=ambient, advanced=advanced
            )
            self.assertEqual(code, 0, output)
            settings = pc.read_env_file(saved_settings(output))
            for name in pc.GRAFANA_LIVE_KEYS:
                self.assertNotIn(name, settings)
            run_sh = (launch_dir / "run.sh").read_text()
            self.assertIn(f"  -e {pc.GRAFANA_LIVE_URL_KEY}={url}", run_sh)
            self.assertIn(f"  -e {pc.GRAFANA_LIVE_TOKEN_FILE_KEY}={token_file}", run_sh)
            shutil.rmtree(launch_dir, ignore_errors=True)

    def run_pair_setup(
        self,
        directory: str,
        budget: str,
        environ: dict[str, str] | None = None,
    ) -> tuple[int, str, Path]:
        """One native setup with the pair answered; defaults everywhere else.

        The advanced answers are positional, in the order the wizard asks them,
        like the other wizard tests in this file: the pair sits between the WSL2
        host-memory menu and the tool-forwarding question.
        """
        advanced = [
            "",  # PLE placement menu: Enter keeps ram
            "/ple-unused",  # the snapshot path it asks for next
            "",  # WSL2 host memory
            directory,
            budget,
            "",  # forward tools
            "",  # MTP width policy: the qualified tiered
            "",
            "",
            "",  # capacity, slots, KV cap: recipe defaults
            "",  # Grafana Live: blank destination, no token file question
            "",
            "",  # TP ranks and build jobs: recipe defaults
            "/opt/nixl",
            str(self.venv / "bin" / "sglang"),
            str(self.venv / "bin" / "python"),
        ]
        code, output, path = self.run_setup(
            [""]
            + self.basics(str(self.next_model))
            + ["y"]
            + advanced
            + ["y"],  # the advanced gate, then the save confirmation
            environ=environ,
        )
        return code, output, path

    def test_an_explicit_clear_survives_a_key_the_file_never_had(self):
        # A fresh setup, the feature carried only by the caller's shell, and the
        # operator answers `none`: the clear has to be written down as a decision.
        # Omitting the key instead would leave the next launch inheriting exactly
        # the value the operator just switched off.
        ambient = {
            pc.MM_CACHE_DIR_KEY: "/dev/shm/ambient",
            pc.MM_CACHE_SIZE_KEY: "128",
        }
        code, output, path = self.run_pair_setup("none", "off", environ=ambient)
        self.assertEqual(code, 0, output)
        saved = pc.read_env_file(path)
        self.assertEqual(saved[pc.MM_CACHE_DIR_KEY], "")
        self.assertEqual(saved[pc.MM_CACHE_SIZE_KEY], "")
        plan = pc.build_plan(
            "native",
            pc.load_config("native", path, ambient, self.repo),
            ambient,
            repo_root=self.repo,
        )
        self.assertEqual(plan.errors, [])
        # What the launcher is handed is the blank, so it launches with no flags
        # even though the shell around this run still carries the pair.
        self.assertEqual(plan.env[pc.MM_CACHE_DIR_KEY], "")
        self.assertEqual(plan.env[pc.MM_CACHE_SIZE_KEY], "")
        self.assertIn("image preprocessing cache: off", "\n".join(plan.summary))
        self.assertEqual([], launched_cache_flags(plan))

    def test_untouched_default_off_keys_stay_absent_so_inheritance_keeps_working(self):
        # The clear is a word, not the ordinary blank: a first-time setup that
        # presses Enter on both questions saves nothing, so exporting the pair and
        # launching without setup keeps working exactly as the precedence says.
        code, output, path = self.run_pair_setup(
            "",
            "",
            environ={
                pc.MM_CACHE_DIR_KEY: "/dev/shm/ambient",
                pc.MM_CACHE_SIZE_KEY: "64",
            },
        )
        self.assertEqual(code, 0, output)
        saved = pc.read_env_file(path)
        self.assertNotIn(pc.MM_CACHE_DIR_KEY, saved)
        self.assertNotIn(pc.MM_CACHE_SIZE_KEY, saved)
        inherited = pc.build_plan(
            "native",
            pc.load_config("native", path, {}, self.repo),
            {pc.MM_CACHE_DIR_KEY: "/dev/shm/ambient", pc.MM_CACHE_SIZE_KEY: "64"},
            repo_root=self.repo,
        )
        self.assertEqual(inherited.env[pc.MM_CACHE_DIR_KEY], "/dev/shm/ambient")
        self.assertEqual(inherited.env[pc.MM_CACHE_SIZE_KEY], "64")

    def test_a_container_save_records_the_pair_its_launch_uses(self):
        # The generated launch folder reads its own files, so an inherited pair
        # has to appear in the settings that describe it: freezing it into the
        # startup script alone made a later reload report a different launch than
        # the folder actually starts.
        ambient = {
            pc.MM_CACHE_DIR_KEY: "/cache/inherited",
            pc.MM_CACHE_SIZE_KEY: "128",
        }
        code, output, launch_dir, files = self.run_container_setup(environ=ambient)
        self.assertEqual(code, 0, output)
        settings = saved_settings(output)
        saved = pc.read_env_file(settings)
        self.assertEqual(saved[pc.MM_CACHE_DIR_KEY], "/cache/inherited")
        self.assertEqual(saved[pc.MM_CACHE_SIZE_KEY], "128")
        startup = files["start-flash-next-frspec.sh"].read_text()
        self.assertIn("PENNY_MM_PREPROCESS_CACHE_DIR=/cache/inherited", startup)
        self.assertIn("PENNY_MM_PREPROCESS_CACHE_SIZE_MB=128", startup)
        # Reloaded with nothing inherited, the settings describe that same launch.
        reloaded = pc.build_plan(
            "container",
            pc.load_config("container", settings, {}, self.repo),
            {},
            repo_root=self.repo,
        )
        self.assertEqual(reloaded.errors, [])
        self.assertEqual(reloaded.env[pc.MM_CACHE_DIR_KEY], "/cache/inherited")
        self.assertIn(
            "image preprocessing cache: shared at /cache/inherited inside the "
            "container with a 128 MiB budget",
            "\n".join(reloaded.summary),
        )

        # Both keys are recorded, always, because the generated folder decides
        # from its own file: a save that said nothing at all writes the pair blank,
        # and an export that turns up afterwards cannot make that folder share a
        # cache its own startup script never mentions.
        code, output, _, files = self.run_container_setup(
            config_path=self.base / "nothing-said.env"
        )
        self.assertEqual(code, 0, output)
        settings = saved_settings(output)
        saved = pc.read_env_file(settings)
        self.assertEqual(saved[pc.MM_CACHE_DIR_KEY], "")
        self.assertEqual(saved[pc.MM_CACHE_SIZE_KEY], "")
        self.assertIn(
            "PENNY_MM_PREPROCESS_CACHE_DIR=\n",
            files["start-flash-next-frspec.sh"].read_text(),
        )
        changed = pc.build_plan(
            "container",
            pc.load_config(
                "container",
                settings,
                {pc.MM_CACHE_DIR_KEY: "/cache/new", pc.MM_CACHE_SIZE_KEY: "128"},
                self.repo,
            ),
            {pc.MM_CACHE_DIR_KEY: "/cache/new", pc.MM_CACHE_SIZE_KEY: "128"},
            repo_root=self.repo,
        )
        self.assertEqual(changed.errors, [])
        self.assertIn("image preprocessing cache: off", "\n".join(changed.summary))

        # A budget on its own is recorded the same way, directory half blank:
        # the per-worker cache this save chose stays the per-worker cache.
        code, output, _, files = self.run_container_setup(
            environ={pc.MM_CACHE_SIZE_KEY: "256"},
            config_path=self.base / "budget-only.env",
        )
        self.assertEqual(code, 0, output)
        saved = pc.read_env_file(saved_settings(output))
        self.assertEqual(saved[pc.MM_CACHE_DIR_KEY], "")
        self.assertEqual(saved[pc.MM_CACHE_SIZE_KEY], "256")
        later = pc.build_plan(
            "container",
            pc.load_config(
                "container",
                saved_settings(output),
                {pc.MM_CACHE_DIR_KEY: "/cache/later", pc.MM_CACHE_SIZE_KEY: "64"},
                self.repo,
            ),
            {pc.MM_CACHE_DIR_KEY: "/cache/later", pc.MM_CACHE_SIZE_KEY: "64"},
            repo_root=self.repo,
        )
        self.assertEqual(later.errors, [])
        self.assertIn(
            "image preprocessing cache: 256 MiB split across the tokenizer "
            "workers, no shared directory (0 = off)",
            "\n".join(later.summary),
        )

        # Pressing Enter on both questions is the same decision as `none` for a
        # folder: the questions were asked, the answer was nothing.
        code, output, _, files = self.run_container_setup(
            environ=ambient,
            advanced=self.container_advanced(
                {pc.MM_CACHE_DIR_KEY: "", pc.MM_CACHE_SIZE_KEY: ""}
            ),
            config_path=self.base / "entered-blank-container.env",
        )
        self.assertEqual(code, 0, output)
        saved = pc.read_env_file(saved_settings(output))
        self.assertEqual(saved[pc.MM_CACHE_DIR_KEY], "")
        self.assertEqual(saved[pc.MM_CACHE_SIZE_KEY], "")
        reloaded = pc.build_plan(
            "container",
            pc.load_config("container", saved_settings(output), ambient, self.repo),
            ambient,
            repo_root=self.repo,
        )
        self.assertEqual(reloaded.errors, [])
        self.assertIn("image preprocessing cache: off", "\n".join(reloaded.summary))

        # The clear, answered in the advanced section of the same container save:
        # `none` beats the value the shell carries, in the file and in the script.
        code, output, _, files = self.run_container_setup(
            environ=ambient,
            advanced=self.container_advanced(
                {pc.MM_CACHE_DIR_KEY: "none", pc.MM_CACHE_SIZE_KEY: "off"}
            ),
            config_path=self.base / "cleared-container.env",
        )
        self.assertEqual(code, 0, output)
        saved = pc.read_env_file(saved_settings(output))
        self.assertEqual(saved[pc.MM_CACHE_DIR_KEY], "")
        self.assertEqual(saved[pc.MM_CACHE_SIZE_KEY], "")
        startup = files["start-flash-next-frspec.sh"].read_text()
        self.assertIn("PENNY_MM_PREPROCESS_CACHE_DIR=\n", startup)
        self.assertIn("PENNY_MM_PREPROCESS_CACHE_SIZE_MB=\n", startup)
        reloaded = pc.build_plan(
            "container",
            pc.load_config("container", saved_settings(output), ambient, self.repo),
            ambient,
            repo_root=self.repo,
        )
        self.assertEqual(reloaded.errors, [])
        self.assertIn("image preprocessing cache: off", "\n".join(reloaded.summary))

    def test_native_inherited_cache_errors_can_be_repaired_or_disabled(self):
        for inherited, key, answer in (
            ({pc.MM_CACHE_SIZE_KEY: "oops"}, pc.MM_CACHE_SIZE_KEY, "128"),
            (
                {pc.MM_CACHE_SIZE_KEY: "$PENNY_HICACHE_SIZE_GB"},
                pc.MM_CACHE_SIZE_KEY,
                "128",
            ),
            ({pc.MM_CACHE_DIR_KEY: "/dev/shm/cache"}, pc.MM_CACHE_DIR_KEY, "off"),
            (
                {pc.MM_CACHE_DIR_KEY: "relative", pc.MM_CACHE_SIZE_KEY: "128"},
                pc.MM_CACHE_DIR_KEY,
                "/dev/shm/cache",
            ),
        ):
            with self.subTest(inherited=inherited):
                code, output, _ = self.run_setup(
                    ["next"]
                    + self.basics(str(self.next_model))
                    + ["n", key, answer, "y"],
                    environ=inherited,
                )
                self.assertEqual(code, 0, output)
                settings = saved_settings(output)
                config = pc.load_config("native", settings, inherited, self.repo)
                plan = pc.build_plan("native", config, inherited, repo_root=self.repo)
                self.assertEqual(plan.errors, [])
                self.assertEqual(config.values[key], "" if answer == "off" else answer)

    def test_generated_cache_path_with_shell_quotes_checks_cleanly(self):
        directory = "/cache/John's photos $literal"
        code, output, _, _ = self.run_container_setup(
            environ={pc.MM_CACHE_DIR_KEY: directory, pc.MM_CACHE_SIZE_KEY: "128"}
        )
        self.assertEqual(code, 0, output)
        config = pc.load_config("container", saved_settings(output), {}, self.repo)
        plan = pc.build_plan("container", config, {}, repo_root=self.repo)
        self.assertEqual(plan.errors, [])
        self.assertFalse(
            [i for i in plan.warnings if i.key in pc.MM_CACHE_KEYS], plan.warnings
        )

    def test_invalid_mounted_cache_pair_fails_check(self):
        code, output, _, files = self.run_container_setup()
        self.assertEqual(code, 0, output)
        startup = files["start-flash-next-frspec.sh"]
        startup.write_text(
            startup.read_text().replace(
                "PENNY_MM_PREPROCESS_CACHE_DIR=\n",
                "PENNY_MM_PREPROCESS_CACHE_DIR=relative\n",
            )
        )
        config = pc.load_config("container", saved_settings(output), {}, self.repo)
        plan = pc.build_plan("container", config, {}, repo_root=self.repo)
        self.assertTrue(plan.errors)
        self.assertIn("absolute directory", "\n".join(i.message for i in plan.errors))
        code, repaired, _, _ = self.run_container_setup(
            existing=True, config_path=saved_settings(output)
        )
        self.assertEqual(code, 0, repaired)
        repaired_config = pc.load_config(
            "container", saved_settings(repaired), {}, self.repo
        )
        self.assertEqual(
            pc.build_plan("container", repaired_config, {}, repo_root=self.repo).errors,
            [],
        )
        self.assertIn("PENNY_MM_PREPROCESS_CACHE_DIR=relative", startup.read_text())

    def test_cache_template_pair_is_rewritten_or_rejected_before_saving(self):
        templates = self.repo / pc.LAUNCH_RELPATH
        source = templates.resolve()
        templates.unlink()
        shutil.copytree(source, templates)
        template = templates / "config" / "start-flash-next-frspec.sh"
        original = template.read_text()
        for variant in ("edited", "missing", "multiline"):
            with self.subTest(variant=variant):
                directory_line = {
                    "edited": "PENNY_MM_PREPROCESS_CACHE_DIR=/cache/old\n",
                    "missing": "",
                    "multiline": "PENNY_MM_PREPROCESS_CACHE_DIR='/cache/old\nother'\n",
                }[variant]
                template.write_text(
                    original.replace(
                        "PENNY_MM_PREPROCESS_CACHE_DIR=\n",
                        directory_line,
                    ).replace(
                        "PENNY_MM_PREPROCESS_CACHE_SIZE_MB=\n",
                        "PENNY_MM_PREPROCESS_CACHE_SIZE_MB=128\n",
                    )
                )
                code, output, _, files = self.run_container_setup(
                    advanced=self.container_advanced(
                        {
                            pc.MM_CACHE_DIR_KEY: "none",
                            pc.MM_CACHE_SIZE_KEY: "none",
                        }
                    ),
                    config_path=self.base / f"template-{variant}.env",
                )
                if variant != "edited":
                    self.assertEqual(code, 4, output)
                    self.assertIn("Cannot write", output)
                    self.assertFalse(
                        any(line.startswith("Saved ") for line in output.splitlines())
                    )
                else:
                    self.assertEqual(code, 0, output)
                    text = files[template.name].read_text()
                    self.assertIn("PENNY_MM_PREPROCESS_CACHE_DIR=\n", text)
                    self.assertIn("PENNY_MM_PREPROCESS_CACHE_SIZE_MB=\n", text)

    def test_mounted_cache_assignment_forms_are_not_silently_misread(self):
        code, output, _, files = self.run_container_setup()
        self.assertEqual(code, 0, output)
        startup = files["start-flash-next-frspec.sh"]
        original = startup.read_text()
        config = pc.load_config("container", saved_settings(output), {}, self.repo)
        for directory, budget in (
            ("export PENNY_MM_PREPROCESS_CACHE_DIR=relative", ""),
            ("PENNY_MM_PREPROCESS_CACHE_DIR=relative", "$CACHE_BUDGET"),
            ("export PENNY_MM_PREPROCESS_CACHE_DIR=relative # scratch", "128"),
            ("PENNY_MM_PREPROCESS_CACHE_DIR=/cache/photos", "0 # old choice"),
            ("PENNY_MM_PREPROCESS_CACHE_DIR=#invalid", ""),
            ("PENNY_MM_PREPROCESS_CACHE_DIR=", "#invalid"),
        ):
            with self.subTest(directory=directory, budget=budget):
                startup.write_text(
                    original.replace(
                        "PENNY_MM_PREPROCESS_CACHE_DIR=\n", directory + "\n"
                    ).replace(
                        "PENNY_MM_PREPROCESS_CACHE_SIZE_MB=\n",
                        "PENNY_MM_PREPROCESS_CACHE_SIZE_MB=" + budget + "\n",
                    )
                )
                plan = pc.build_plan("container", config, {}, repo_root=self.repo)
                self.assertTrue(plan.errors)
        startup.write_text(
            original.replace(
                "PENNY_MM_PREPROCESS_CACHE_DIR=\n",
                "PENNY_MM_PREPROCESS_CACHE_DIR= /cache/photos\n",
            )
        )
        plan = pc.build_plan("container", config, {}, repo_root=self.repo)
        self.assertTrue([i for i in plan.issues if i.key in pc.MM_CACHE_KEYS])
        startup.write_bytes(original.encode() + b"\n# encoded \xe9\n")
        plan = pc.build_plan("container", config, {}, repo_root=self.repo)
        self.assertTrue([i for i in plan.warnings if i.key in pc.MM_CACHE_KEYS])
        for directory, budget, expected_dir, expected_budget in (
            ("", "128\r", "", "128"),
            ("/cache/photos#v1\u00a0 # keep", "128", "/cache/photos#v1", "128"),
        ):
            with self.subTest(directory=directory, budget=budget):
                startup.write_bytes(
                    (
                        f"{pc.MM_CACHE_DIR_KEY}={directory}\n"
                        f"{pc.MM_CACHE_SIZE_KEY}={budget}\n"
                    ).encode()
                )
                self.assertIsNotNone(
                    pc._startup_file_cache_issue(
                        startup,
                        {
                            pc.MM_CACHE_DIR_KEY: expected_dir,
                            pc.MM_CACHE_SIZE_KEY: expected_budget,
                        },
                    )
                )

    def test_inherited_cache_values_are_checked_before_serialization(self):
        for mode in ("native", "container"):
            for key, value, replacement in (
                (pc.MM_CACHE_SIZE_KEY, "128\r", "128"),
                (pc.MM_CACHE_DIR_KEY, "/cache/photos\n", "/cache/photos"),
                (
                    pc.MM_CACHE_DIR_KEY,
                    "/cache/photos\nNCCL_P2P_DISABLE=1",
                    "/cache/photos",
                ),
            ):
                with self.subTest(mode=mode, key=key, value=value):
                    ambient = {pc.MM_CACHE_SIZE_KEY: "128", key: value}
                    if mode == "container":
                        code, output, _, _ = self.run_container_setup(
                            environ=ambient, before_save=(key, replacement)
                        )
                    else:
                        code, output, _ = self.run_setup(
                            ["next"]
                            + self.basics(str(self.next_model))
                            + ["n", key, replacement, "y"],
                            environ=ambient,
                        )
                    self.assertEqual(code, 0, output)
                    saved = pc.read_env_file(saved_settings(output))
                    self.assertEqual(saved[key], replacement)
                    self.assertNotIn("NCCL_P2P_DISABLE", saved)
                    self.assertIn("Not ready to save", output)

    def test_an_unusable_inherited_budget_is_correctable_and_not_trimmed(self):
        # An exported value is what this container launch would use, so the save has
        # to end up describing it; one the settings cannot carry is named among the
        # correctable inputs instead of refusing the whole save from under the menu,
        # and it is never trimmed into validity on the operator's behalf.
        for exported, phrase, fix, wanted in (
            ("oops", "whole number of MiB", ("1", "512"), "512"),
            ("$PENNY_HICACHE_SIZE_GB", "whole number of MiB", ("1", "512"), "512"),
            (" 512 ", "leading or trailing spaces", ("1", "256"), "256"),
            ("oops", "whole number of MiB", ("c",), ""),
            # The exact reproduction: the only row offered is re-enter or cancel, so
            # an answer that tries to save past the pair cancels the session instead
            # of writing a settings file and a startup script that disagree.
            ("oops", "whole number of MiB", ("s",), "save-anyway"),
        ):
            with self.subTest(exported=exported, fix=fix):
                destination = self.base / f"unusable-{wanted}.env"
                if wanted == "save-anyway":
                    # The only rows offered are re-enter and cancel; an answer that
                    # tries to save past the pair leaves the session, and the printed
                    # menu names the refusal.
                    with self.assertRaises(ps.Cancelled):
                        self.run_container_setup(
                            environ={pc.MM_CACHE_SIZE_KEY: exported},
                            before_save=list(fix),
                            save="y",
                            config_path=destination,
                        )
                    self.assertFalse(destination.exists())
                    continue
                code, output, _, files = self.run_container_setup(
                    environ={pc.MM_CACHE_SIZE_KEY: exported},
                    before_save=list(fix),
                    save="y",
                    config_path=destination,
                )
                self.assertIn(phrase, output)
                self.assertIn("re-enter PENNY_MM_PREPROCESS_CACHE_SIZE_MB", output)
                # No 'save despite these errors' row: a pair this file cannot state
                # is not something an operator can save past.
                self.assertNotIn("save despite these errors", output)
                if fix[0] == "c":
                    # Cancelled: nothing is written, and no partial folder is left.
                    self.assertEqual(code, 3, output)
                    continue
                self.assertEqual(code, 0, output)
                saved = pc.read_env_file(saved_settings(output))
                self.assertEqual(saved[pc.MM_CACHE_SIZE_KEY], wanted)
                self.assertEqual(saved[pc.MM_CACHE_DIR_KEY], "")
                self.assertIn(
                    f"PENNY_MM_PREPROCESS_CACHE_SIZE_MB={wanted}".rstrip(),
                    files["start-flash-next-frspec.sh"].read_text(),
                )

    def test_a_container_folder_generated_before_the_settings_are_not_claimed(self):
        # The startup script decides this pair for a container launch. A folder
        # written before the settings existed has nothing to decide from, so an
        # exported pair has to be named as that mismatch rather than reported as a
        # cache this folder would run.
        ambient = {
            pc.MM_CACHE_DIR_KEY: "/cache/older-folder",
            pc.MM_CACHE_SIZE_KEY: "128",
        }
        code, output, _, files = self.run_container_setup(
            answers={"LAUNCH_DIR": str(self.base / "older launch")},
            environ=ambient,
            config_path=self.base / "older-folder.env",
        )
        self.assertEqual(code, 0, output)
        startup = files["start-flash-next-frspec.sh"]
        startup.write_text(
            "\n".join(
                line
                for line in startup.read_text().splitlines()
                if not line.startswith("PENNY_MM_PREPROCESS_CACHE")
            )
            + "\n"
        )
        plan = pc.build_plan(
            "container",
            pc.load_config("container", saved_settings(output), ambient, self.repo),
            ambient,
            repo_root=self.repo,
        )
        self.assertEqual(plan.errors, [])
        warnings = "\n".join(i.message for i in plan.warnings)
        self.assertIn("predates these settings entirely", warnings)
        self.assertIn(str(startup), warnings)

        # The same folder the other way round, which is how the settings stay off:
        # saved without the cache, then given a directory and a budget by hand in the
        # file that decides. The check has to name both pairs rather than report OFF.
        code, output, _, files = self.run_container_setup(
            answers={"LAUNCH_DIR": str(self.base / "hand edited")},
            config_path=self.base / "hand-edited.env",
        )
        self.assertEqual(code, 0, output)
        startup = files["start-flash-next-frspec.sh"]
        text = startup.read_text()
        startup.write_text(
            text.replace(
                "PENNY_MM_PREPROCESS_CACHE_DIR=\n",
                "PENNY_MM_PREPROCESS_CACHE_DIR=/cache/hand-edit\n",
            ).replace(
                "PENNY_MM_PREPROCESS_CACHE_SIZE_MB=\n",
                "PENNY_MM_PREPROCESS_CACHE_SIZE_MB=512\n",
            )
        )
        plan = pc.build_plan(
            "container",
            pc.load_config("container", saved_settings(output), {}, self.repo),
            {},
            repo_root=self.repo,
        )
        self.assertEqual(plan.errors, [])
        warnings = "\n".join(i.message for i in plan.warnings)
        self.assertIn("'/cache/hand-edit' / '512'", warnings)
        self.assertIn("where this configuration says", warnings)
        self.assertIn(str(startup), warnings)

    def test_a_malformed_saved_budget_is_corrected_by_name_not_saved_past(self):
        # A value the previous file (or a hand edit) left behind is not allowed to
        # refuse the whole save from under the menu, and is not something to agree to
        # either: it is named, re-entered or cancelled, and the untouched half of the
        # pair stays unsaid, because natively an unsaved key keeps inheriting.
        existing = (
            f"{pc.PROFILE_KEY}=next\n"
            f"TARGET_MODEL={pc.quote_value(str(self.next_model))}\n"
            f"CACHE_BASE={pc.quote_value(str(self.cache))}\n"
            f"NIXL_STORAGE_BASE={pc.quote_value(str(self.nixl))}\n"
            f"{pc.MM_CACHE_SIZE_KEY}=oops\n"
        )
        for fix, wanted in ((["1", "512"], "fixed"), (["c"], "cancelled")):
            with self.subTest(fix=fix):
                code, output, path = self.run_setup(
                    ["next"] + self.basics(str(self.next_model)) + ["n", *fix, "y"],
                    existing=existing,
                    config_path=self.base / f"carried-{wanted}.env",
                )
                self.assertIn(
                    "PENNY_MM_PREPROCESS_CACHE_SIZE_MB must be a whole number of MiB",
                    output,
                )
                self.assertIn("re-enter PENNY_MM_PREPROCESS_CACHE_SIZE_MB", output)
                self.assertNotIn("save despite these errors", output)
                if wanted == "cancelled":
                    # The file the operator came in with keeps the value that needs
                    # fixing, and no half-decided new set appears beside it.
                    self.assertEqual(code, 3, output)
                    self.assertEqual(path.read_text(), existing)
                    self.assertEqual(list(path.parent.glob(f"{path.stem}*")), [path])
                    continue
                self.assertEqual(code, 0, output)
                saved = pc.read_env_file(path)
                self.assertEqual(saved[pc.MM_CACHE_SIZE_KEY], "512")
                self.assertNotIn(pc.MM_CACHE_DIR_KEY, saved)

    def test_small_hicache_size_is_saved_and_only_junk_is_reasked(self):
        # 1 GB is a real choice (the pool code warns about a smaller-than-device
        # pool instead of clamping), while 0/negative/fractional/nonnumeric is
        # re-asked without ever losing the blank default.
        for size in ("1", "2"):
            code, output, path = self.run_setup(
                ["next"] + self.basics(str(self.next_model), hicache=size) + ["n", "y"]
            )
            self.assertEqual(code, 0, output)
            saved = pc.read_env_file(path)
            self.assertEqual(saved["PENNY_HICACHE_SIZE_GB"], size)
            plan = pc.build_plan(
                "native",
                pc.load_config("native", path, {}, self.repo),
                {},
                repo_root=self.repo,
            )
            self.assertEqual(plan.env["PENNY_HICACHE_SIZE_GB"], size)
        fields = self.basics(str(self.next_model))
        code, output, path = self.run_setup(
            ["next"]
            + fields[:8]
            + ["0", "-1", "1.5", "two", ""]  # junk is re-asked, Enter = blank
            + fields[9:]
            + ["n", "y"],
            config_path=self.base / "junk-hicache.env",
        )
        self.assertEqual(code, 0, output)
        for junk in ("0", "-1", "1.5", "two"):
            self.assertIn(f"must be a positive integer, got '{junk}'", output)
        # Enter after the re-asks is still the documented blank: a never-saved
        # optional key stays absent from the file, which means 'the recipe
        # decides' and exports nothing to the recipe.
        self.assertNotIn("PENNY_HICACHE_SIZE_GB", pc.read_env_file(path))
        plan = pc.build_plan(
            "native",
            pc.load_config("native", path, {}, self.repo),
            {},
            repo_root=self.repo,
        )
        self.assertNotIn("PENNY_HICACHE_SIZE_GB", plan.env)
        self.assertIn(
            "RAM cache (HiCache): 32 GB as --hicache-size", "\n".join(plan.summary)
        )

    def test_saved_installation_overrides_survive_a_normal_run_and_advance_next(self):
        # Honouring existing saved overrides: an advanced key the declined
        # section never asked about stays byte-identical, and when the operator
        # does open the advanced section the saved value is the offered default.
        existing = (
            f"{pc.PROFILE_KEY}=next\n"
            f"TARGET_MODEL={pc.quote_value(str(self.next_model))}\n"
            f"CACHE_BASE={pc.quote_value(str(self.cache))}\n"
            f"NIXL_STORAGE_BASE={pc.quote_value(str(self.nixl))}\n"
            "PENNY_HICACHE_SIZE_GB=2\n"
            "PENNY_BUILD_JOBS=8\n"
        )
        code, output, path = self.run_setup(
            [""] + self.basics("") + ["n", "y"], existing=existing
        )
        self.assertEqual(code, 0, output)
        saved = pc.read_env_file(path)
        self.assertEqual(saved["PENNY_HICACHE_SIZE_GB"], "2")
        self.assertEqual(saved["PENNY_BUILD_JOBS"], "8")
        # Enter on the shown RAM size keeps the saved 2 GB.
        self.assertIn("variable PENNY_HICACHE_SIZE_GB", output)
        # Opening the advanced section offers the saved jobs count as default.
        # Thirteen answers cover the advanced keys (the menus, the capacity
        # knobs, the install paths); every one of them presses Enter.
        code, output, path = self.run_setup(
            [""]
            + self.basics("")
            + [
                "y",
                "",  # PLE menu: ram
                "/nvme-unused-with-ram",  # snapshot path
                "false",  # online FP8
                "",  # WSL2 pinned host memory
                "",  # image cache directory: blank leaves it off
                "",  # image cache budget: blank keeps the runtime's own default
                "true",  # unknown tools
                "",  # MTP width policy: Enter keeps the qualified tiered
                "",
                "",
                "",
                "",
                "",  # capacity + TP + jobs
                "",  # Grafana Live: blank destination, no token file question
                "/opt/nixl",  # NIXL prefix
                str(self.venv / "bin" / "sglang"),
                str(self.venv / "bin" / "python"),
            ]
            + ["y"],
            existing=existing,
        )
        self.assertEqual(code, 0, output)
        self.assertIn(
            "Build jobs for first-start compilation (empty = recipe " "default) [8]",
            output,
        )
        self.assertEqual(pc.read_env_file(path)["PENNY_BUILD_JOBS"], "8")

    def test_container_save_generates_the_ordinary_launch_files(self):
        # The beta configurator writes the same files the manual guide ships
        # (run.sh + a startup script + the NIXL TOML) with the saved settings in
        # their own settings block, so the launch afterwards needs no host
        # Python, no checkout, no Compose and no .env.
        code, output, launch_dir, files = self.run_container_setup()
        self.assertEqual(code, 0, output)
        self.assertIn("Launch files written in", output)
        self.assertEqual(
            sorted(files), ["nixl-posix-frspec.toml", "start-flash-next-frspec.sh"]
        )
        run_sh = (launch_dir / "run.sh").read_text()
        startup = files["start-flash-next-frspec.sh"].read_text()
        self.assertEqual((launch_dir / "run.sh").stat().st_mode & 0o111, 0o111)
        self.assertIn("HOST_MODELS_ROOT=", run_sh)
        self.assertIn(str(self.base / "host models"), run_sh)
        self.assertIn("\nNIXL=on\n", run_sh)
        self.assertIn("\nNIXL=on\n", startup)
        self.assertIn("TARGET_MODEL=/models/RadixArk-Qwen3.8-Flash-Next-NVFP4", startup)
        # The generated launcher starts the generated script, by name.
        self.assertIn("$SCRIPT_DIR/config/start-flash-next-frspec.sh", run_sh)
        self.assertIn("Start it with:", output)

    def test_declining_the_save_changes_neither_settings_nor_launch_files(self):
        # The changed decision is the case that matters: the saved tier goes on
        # to off. Declining at the gate has to leave the previous settings file
        # and launch folder byte-identical, create nothing new, and not
        # advertise a launch built from the rejected settings.
        code, output, launch_dir, files = self.run_container_setup()
        self.assertEqual(code, 0, output)
        settings = saved_settings(output)
        config_before = settings.read_bytes()
        run_sh = launch_dir / "run.sh"
        startup = files["start-flash-next-frspec.sh"]
        run_before, startup_before = run_sh.read_bytes(), startup.read_bytes()
        self.assertIn(b"NIXL=on", run_before)
        self.assertIn(b"NIXL=on", startup_before)

        code, output, _dir, _files = self.run_container_setup(
            existing=True,
            answers={"NIXL": "2"},
            save="2",
            config_path=settings,
        )  # off, then 'no'
        self.assertEqual(code, 3, output)
        self.assertIn("Cancelled; nothing was written", output)
        # The question named the fresh outputs it was offering, so the answer
        # was informed; declining wrote none of them.
        self.assertIn("Save a new settings file as", output)
        self.assertIn("launch files in", output)
        self.assertNotIn("Saved ", output)
        self.assertEqual(settings.read_bytes(), config_before)
        self.assertEqual(run_sh.read_bytes(), run_before)
        self.assertEqual(startup.read_bytes(), startup_before)
        self.assertEqual(
            sorted(p.name for p in launch_dir.parent.iterdir()), [launch_dir.name]
        )
        # Nothing on screen offers the launch the operator just refused.
        self.assertNotIn("--no-nixl", output)
        self.assertNotIn("Start it with:", output)

    def test_cancel_at_the_save_gate_leaves_the_previous_set_in_place(self):
        # 'q' (or EOF) is a decline with no write at all: the previous save and
        # its launch files stay exactly as they were.
        code, output, launch_dir, files = self.run_container_setup()
        self.assertEqual(code, 0)
        settings = saved_settings(output)
        config_before = settings.read_bytes()
        run_before = (launch_dir / "run.sh").read_bytes()
        startup = files["start-flash-next-frspec.sh"]
        startup_before = startup.read_bytes()

        with self.assertRaises(ps.Cancelled):
            self.run_container_setup(
                existing=True,
                answers={"NIXL": "2"},
                save="q",
                config_path=settings,
            )
        self.assertEqual(settings.read_bytes(), config_before)
        self.assertEqual((launch_dir / "run.sh").read_bytes(), run_before)
        self.assertEqual(startup.read_bytes(), startup_before)
        self.assertEqual(
            sorted(p.name for p in launch_dir.parent.iterdir()), [launch_dir.name]
        )

    def test_two_saves_produce_distinct_usable_sets(self):
        # The same on-to-off decision, agreed: it lands in a NEW settings file
        # and a NEW launch folder. Every file of the first save keeps its exact
        # bytes and mode, and each printed command names only its own outputs.
        _code, output, launch_dir, files = self.run_container_setup()
        first_settings = saved_settings(output)
        first_run = (launch_dir / "run.sh").read_bytes()
        startup = files["start-flash-next-frspec.sh"]
        first_startup = startup.read_bytes()
        first_toml = files["nixl-posix-frspec.toml"].read_bytes()
        first_mode = (launch_dir / "run.sh").stat().st_mode & 0o777

        code, output, second_dir, second_files = self.run_container_setup(
            existing=True,
            answers={"NIXL": "2"},
            save="",
            config_path=first_settings,
        )  # off
        self.assertEqual(code, 0, output)
        second_settings = saved_settings(output)
        self.assertNotEqual(second_settings, first_settings)
        self.assertNotEqual(second_dir, launch_dir)
        # Re-saving onto its own output and saved LAUNCH_DIR replaces the one
        # generated suffix instead of stacking another timestamp on it.
        self.assertRegex(
            second_settings.name, r"^pennyroyal-\d{8}T\d{6}(?:-\d+)?\.env$"
        )
        self.assertRegex(
            second_dir.name, r"^pennyroyal-container-\d{8}T\d{6}(?:-\d+)?$"
        )
        saved = pc.read_env_file(second_settings)
        self.assertEqual(saved["NIXL"], "off")
        # The saved settings resolve to the same fresh set the command names.
        self.assertEqual(saved["LAUNCH_DIR"], str(second_dir))
        self.assertIn("\nNIXL=off\n", (second_dir / "run.sh").read_text())
        self.assertIn(
            "\nNIXL=off\n", second_files["start-flash-next-frspec.sh"].read_text()
        )
        # With the tier off the set has no TOML at all, and the printed
        # command (and only it) names the new folder.
        self.assertEqual(sorted(second_files), ["start-flash-next-frspec.sh"])
        self.assertIn(str(second_dir), output)
        self.assertIn("--no-nixl", output)
        # The previous save is untouched: bytes and modes as they were.
        self.assertEqual((launch_dir / "run.sh").read_bytes(), first_run)
        self.assertEqual(startup.read_bytes(), first_startup)
        self.assertEqual(files["nixl-posix-frspec.toml"].read_bytes(), first_toml)
        self.assertEqual((launch_dir / "run.sh").stat().st_mode & 0o777, first_mode)

    def test_container_disk_tier_off_asks_no_nixl_root_and_writes_no_toml(self):
        code, output, launch_dir, files = self.run_container_setup(
            answers={"NIXL": "2"}, drop=("HOST_NIXL_STORAGE_BASE",)
        )
        self.assertEqual(code, 0, output)
        # No root question at all, so there is no path nobody would use.
        self.assertNotIn("HOST_NIXL_STORAGE_BASE", output.split("Review")[0])
        self.assertNotIn(
            "HOST_NIXL_STORAGE_BASE", pc.read_env_file(saved_settings(output))
        )
        self.assertEqual(sorted(files), ["start-flash-next-frspec.sh"])
        self.assertIn("\nNIXL=off\n", (launch_dir / "run.sh").read_text())
        self.assertIn("\nNIXL=off\n", files["start-flash-next-frspec.sh"].read_text())
        # The budget question stays where it is: a cap is not this switch.
        self.assertIn(
            "0 = unlimited budget, not an off switch", output.split("Review")[0]
        )

    def container_advanced(self, overrides: dict[str, str]) -> list[str]:
        """Container advanced answers by key, in the order the wizard asks them."""
        wanted = {"PENNY_PLE_NVME_MODEL": str(self.base / "ple-unused"), **overrides}
        return [
            wanted.get(name, "")
            for name in ps.ordered_names("container", advanced=True)
        ]

    def run_container_setup(
        self,
        answers: dict[str, str] | None = None,
        drop: tuple[str, ...] = (),
        existing: bool = False,
        save: str = "",
        before_save: tuple[str, ...] = (),
        environ: dict[str, str] | None = None,
        advanced: list[str] | None = None,  # raw answers for the advanced section
        config_path: Path | None = None,
    ) -> tuple[int, str, Path, dict]:
        """Drive the container wizard with the listed answers, keeping defaults.

        One gate at the end covers the whole save (the settings file plus the
        launch files generated from it), so `save` is the only yes/no answer and
        declining must leave every one of those files as it was.

        Returns the exit code, everything printed, the launch directory the
        settings named, and the files the save wrote inside its config/.
        """
        host_root = self.base / "host models"
        host_root.mkdir(exist_ok=True)
        (host_root / "RadixArk-Qwen3.8-Flash-Next-NVFP4").mkdir(exist_ok=True)
        (self.base / "cache").mkdir(exist_ok=True)
        (self.base / "nixl").mkdir(exist_ok=True)
        given = {
            "HOST_MODELS_ROOT": str(host_root),
            "HOST_CACHE_BASE": str(self.base / "cache"),
            "HOST_NIXL_STORAGE_BASE": str(self.base / "nixl"),
        }
        given.update(answers or {})
        names = [
            name
            for name in ps.ordered_names("container")
            if name != "DRAFT_MODEL" and name not in drop
        ]
        # Enter everywhere the defaults are right: profile (kept on a rerun),
        # the advanced gate, and the save confirmation.
        lines = ["" if existing else "1"]
        lines += [given.get(name, "") if name in given else "" for name in names]
        # The advanced gate (opened when the caller names answers for it), any
        # answer needed by the validation menu (a saved proposal that is not
        # ready), then the single save gate that also covers the generated files.
        lines += [""] if advanced is None else ["y", *advanced]
        lines += [*before_save, save]
        out = io.StringIO()
        prompt = ps.Prompt(
            stdin=io.StringIO("".join(line + "\n" for line in lines)), stdout=out
        )
        code = ps.run_session(
            "container",
            config_path or self.config_path,
            dict(environ or {}),
            prompt,
            self.repo,
            home=self.base / "isolated-home",
        )
        output = out.getvalue()
        # A save is a NEW folder, so the helper trusts only what the wizard
        # printed: the directory in its 'Start it with' command.
        launch_dir = (
            printed_launch_dir(output)
            if code == 0
            else self.base / "isolated-home" / "pennyroyal-container"
        )
        files = (
            {path.name: path for path in (launch_dir / "config").iterdir()}
            if (launch_dir / "config").is_dir()
            else {}
        )
        return code, output, launch_dir, files

    def test_mixup_checkpoint_blocks_save_as_clear_error(self):
        # A dense checkpoint on the next profile is the parent's mixup case.
        code, output, path = self.run_setup(
            ["next"] + self.basics(str(self.dense_model)) + ["n", ""]
        )  # Enter keeps the cancel row
        self.assertEqual(code, 3, output)
        self.assertIn("clear mixup", output)
        self.assertFalse(path.exists())

    def run_draft_profile_setup(
        self, answers: list[str], **kwargs
    ) -> tuple[int, str, Path]:
        """run_setup, but an EOF names the skipped question instead of masking it.

        A profile whose draft question is skipped consumes one answer too many
        further down the script, and the session then dies at EOF; that is the
        defect, so say so rather than reporting an unexplained Cancelled.
        """
        try:
            return self.run_setup(answers, **kwargs)
        except ps.Cancelled as exc:
            return self.fail(
                "the wizard stopped before finishing (a question this profile "
                f"needs was skipped, or the answers fell out of step): {exc}"
            )

    def test_next_dflash2_asks_for_the_draft_its_recipe_requires(self):
        # The wizard, not just the plan builder: skipping DRAFT_MODEL left a
        # fresh next-dflash2 setup writing a file that only failed the
        # required-draft check at launch time.
        code, output, path = self.run_draft_profile_setup(
            ["next-dflash2"]
            + self.basics(str(self.next_model), draft=str(self.next_draft))
            + ["n", "y"]
        )
        self.assertEqual(code, 0, output)
        self.assertIn(pc.KEY_SPECS["DRAFT_MODEL"].prompt, output)
        saved = pc.read_env_file(path)
        self.assertEqual(saved[pc.PROFILE_KEY], "next-dflash2")
        self.assertEqual(saved["DRAFT_MODEL"], str(self.next_draft))
        plan = pc.build_plan(
            "native", pc.load_config("native", path, {}, self.repo), {}
        )
        self.assertEqual(plan.errors, [])

    def test_next_dflash2_reasks_a_blank_draft(self):
        # The draft is required for this profile: an empty answer is refused and
        # asked again, so the wizard cannot write a file that its own recipe
        # rejects at launch.
        answers = self.basics(str(self.next_model), draft="")
        # basics() puts the draft answer after the target; the re-ask answer goes
        # right behind the refused blank.
        answers.insert(4, str(self.next_draft))
        code, output, path = self.run_draft_profile_setup(
            ["next-dflash2"] + answers + ["n", "y"]
        )
        self.assertEqual(code, 0, output)
        self.assertEqual(output.count(pc.KEY_SPECS["DRAFT_MODEL"].prompt), 2)
        self.assertEqual(pc.read_env_file(path)["DRAFT_MODEL"], str(self.next_draft))

    def test_switching_from_27b_reasks_the_draft_and_a_new_path_replaces_it(self):
        # Carrying the saved 27B draft into a Flash-Next draft silently drafts
        # the wrong model: switching profiles has to surface the question.
        existing = (
            f"{pc.PROFILE_KEY}=27b\n"
            f"TARGET_MODEL={pc.quote_value(str(self.dense_model))}\n"
            f"DRAFT_MODEL={pc.quote_value(str(self.draft_model))}\n"
            f"CACHE_BASE={pc.quote_value(str(self.cache))}\n"
            f"NIXL_STORAGE_BASE={pc.quote_value(str(self.nixl))}\n"
        )
        code, output, path = self.run_setup(
            ["next-dflash2"]
            + self.basics(str(self.next_model), draft=str(self.next_draft))
            + ["n", "y"],
            existing=existing,
        )
        self.assertEqual(code, 0, output)
        self.assertIn(pc.KEY_SPECS["DRAFT_MODEL"].prompt, output)
        saved = pc.read_env_file(path)
        self.assertEqual(saved[pc.PROFILE_KEY], "next-dflash2")
        self.assertEqual(saved["TARGET_MODEL"], str(self.next_model))
        self.assertEqual(saved["DRAFT_MODEL"], str(self.next_draft))

    def test_nextn_profiles_still_neither_ask_nor_drop_the_draft(self):
        # Preservation: NEXTN drafts with the target's own MTP layer, so the
        # question stays hidden, and a draft left in the file by an earlier
        # 27b choice is carried through untouched rather than deleted.
        existing = (
            f"{pc.PROFILE_KEY}=27b\n"
            f"TARGET_MODEL={pc.quote_value(str(self.dense_model))}\n"
            f"DRAFT_MODEL={pc.quote_value(str(self.draft_model))}\n"
            f"CACHE_BASE={pc.quote_value(str(self.cache))}\n"
            f"NIXL_STORAGE_BASE={pc.quote_value(str(self.nixl))}\n"
        )
        code, output, path = self.run_setup(
            ["next-plain"] + self.basics(str(self.next_model)) + ["n", "y"],
            existing=existing,
        )
        self.assertEqual(code, 0, output)
        self.assertNotIn(pc.KEY_SPECS["DRAFT_MODEL"].prompt, output)
        self.assertEqual(pc.read_env_file(path)["DRAFT_MODEL"], str(self.draft_model))

    def test_27b_never_offers_a_knob_its_recipe_pins(self):
        # The wizard asks about what the selected profile can actually honour:
        # 27b fixes capacity, TP and PLE placement in its own recipe, so those
        # questions would promise tuning that never reaches the server. Its KV
        # pool is left to the engine unless the operator caps it, so the
        # optional token cap is still asked about and may stay blank.
        code, output, path = self.run_setup(
            ["3"]
            + self.basics(str(self.dense_model), draft=str(self.draft_model))
            + [
                "y",  # yes to the advanced section
                str(self.base / "ple-unused"),  # junk: the host-memory menu rejects it
                "false",  # WSL2 host-memory workaround
                "",  # image cache directory: blank leaves it off
                "",  # image cache budget: blank keeps the runtime's own default
                "true",  # unknown tools
                "",  # max total tokens: blank = sized by the engine
                "",  # Grafana Live: blank destination, no token file question
                "",  # build jobs
                "/opt/nixl",  # NIXL prefix
                str(self.venv / "bin" / "sglang"),
                str(self.venv / "bin" / "python"),
                "y",
            ]
        )
        self.assertEqual(code, 0, output)
        asked = output.split("Review")[0]
        for absent in (
            "Max running requests",
            "Max mamba cache size",
            "Tensor-parallel ranks",
            "PLE placement (ram or nvme)",
            "where the PLE embedding table lives",
        ):
            self.assertNotIn(absent, asked)
        self.assertIn("Max total tokens", asked)
        # A compatible saved value is still preserved, not dropped, and a knob
        # this profile has never appears in the file.
        saved = pc.read_env_file(path)
        self.assertEqual(saved["PENNYROYAL_PROFILE"], "27b")
        self.assertNotIn("PENNY_PLE_BACKEND", saved)
        self.assertNotIn("MAX_RUNNING_REQUESTS", saved)
        self.assertNotIn("TP_SIZE", saved)

    def test_incompatible_saved_27b_value_blocks_the_save_with_a_reason(self):
        # Hide the knob, but never quietly accept a value the recipe ignores:
        # an edited-in MAX_RUNNING_REQUESTS on 27b is named, and the file keeps
        # the shape it had until the operator fixes it or cancels.
        existing = (
            f"{pc.PROFILE_KEY}=27b\n"
            f"TARGET_MODEL={pc.quote_value(str(self.dense_model))}\n"
            f"DRAFT_MODEL={pc.quote_value(str(self.draft_model))}\n"
            f"CACHE_BASE={pc.quote_value(str(self.cache))}\n"
            f"NIXL_STORAGE_BASE={pc.quote_value(str(self.nixl))}\n"
            "MAX_RUNNING_REQUESTS=8\n"
        )
        code, output, path = self.run_setup(
            [""] + self.basics("", draft=str(self.draft_model)) + ["n", ""],
            existing=existing,
        )
        self.assertEqual(code, 3, output)
        self.assertIn("MAX_RUNNING_REQUESTS=8", output)
        self.assertIn("is not a setting of the 27b profile", output)
        self.assertIn("[1] re-enter MAX_RUNNING_REQUESTS", output)
        self.assertEqual(path.read_text(), existing)

    def test_inherited_passthrough_settings_reach_the_generated_files(self):
        # The review's first defect: the operator never answered these two, the
        # caller's shell carries them (what Compose would forward with ${VAR:-}),
        # and the generated launch has to agree with the saved settings.
        inherited = {"PENNY_REASONING_EFFORT": "high", "NCCL_P2P_DISABLE": "1"}
        code, output, launch_dir, files = self.run_container_setup(environ=inherited)
        self.assertEqual(code, 0, output)
        run_sh = (launch_dir / "run.sh").read_text()
        reloaded = pc.build_plan(
            "container",
            pc.load_config("container", saved_settings(output), inherited, self.repo),
            inherited,
            repo_root=self.repo,
        )
        # run.sh owns the -e forwarding, so the values the caller's shell
        # carried have to be baked into the generated file; the launch suite
        # proves a -e line there reaches the captured container command.
        for name, value in sorted(inherited.items()):
            self.assertEqual(reloaded.env[name], value, name)
            self.assertIn(f"  -e {name}={value}\n", run_sh, name)
        self.assertIn("  -e PENNY_REASONING_EFFORT=high\n", run_sh)
        self.assertIn("  -e NCCL_P2P_DISABLE=1\n", run_sh)

    def test_a_blank_optional_answer_agrees_after_reload(self):
        # The review's second defect: the operator leaves an optional knob on
        # Enter while the caller's shell carries a value. A fresh blank used to
        # render the shipped literal into the generated startup while the saved
        # file omitted the key, so the launch a later reload resolved was a
        # different launch. Saving and generating must resolve once, together.
        inherited = {"PENNY_HICACHE_SIZE_GB": "64", "MAX_RUNNING_REQUESTS": "7"}
        code, output, launch_dir, files = self.run_container_setup(environ=inherited)
        self.assertEqual(code, 0, output)
        settings = saved_settings(output)
        saved = pc.read_env_file(settings)
        for name in sorted(inherited):
            self.assertNotIn(name, saved, name)  # left on Enter: never written
        reloaded = pc.build_plan(
            "container",
            pc.load_config("container", settings, inherited, self.repo),
            inherited,
            repo_root=self.repo,
        )
        # Row 1 of the profile menu is the qualified FR-Spec default.
        startup = files["start-flash-next-frspec.sh"].read_text()
        settings = dict(
            line.split("=", 1)
            for line in startup.splitlines()
            if line[:1].isupper() and "=" in line
        )
        # One effective value per knob: the same number in the file that decides
        # the container's launch and in the settings a later run reloads. The
        # shipped literals are 32 and 4, so a stale render fails this.
        for name, literal, wanted in (
            ("PENNY_HICACHE_SIZE_GB", "HICACHE_SIZE_GB", "64"),
            ("MAX_RUNNING_REQUESTS", "MAX_RUNNING_REQUESTS", "7"),
        ):
            self.assertEqual(reloaded.env[name], wanted, name)
            self.assertEqual(
                settings.get(literal), wanted, f"{literal} in the generated startup"
            )
        self.assertIn('--max-running-requests "$MAX_RUNNING_REQUESTS"', startup)
        self.assertIn('--hicache-size "$HICACHE_SIZE_GB"', startup)

    def test_a_failed_write_removes_the_new_set_and_keeps_the_previous(self):
        # The review's half-write regression, on the new contract: an ENOSPC
        # while the fresh set is being written must not leave the settings and
        # run.sh on the new choice with a missing startup script. The whole
        # NEW set is deleted again (folders included); the previous save keeps
        # every byte, and no start command is advertised for the attempt that
        # never completed.
        _code, output, launch_dir, files = self.run_container_setup()
        settings = saved_settings(output)
        settings_before = settings.read_bytes()
        run_before = (launch_dir / "run.sh").read_bytes()
        startup = files["start-flash-next-frspec.sh"]
        startup_before = startup.read_bytes()
        real_fsync = os.fsync
        attempts = {"n": 0}

        def no_space_on_the_last_write(fd):
            attempts["n"] += 1
            if attempts["n"] == 3:  # settings, run.sh, then the startup script
                raise OSError(28, "No space left on device")
            return real_fsync(fd)

        with mock.patch.object(os, "fsync", no_space_on_the_last_write):
            code, output, _dir, _files = self.run_container_setup(
                existing=True,
                answers={"NIXL": "2"},
                save="",
                config_path=settings,
            )  # off
        self.assertEqual(code, 4, output)
        self.assertIn("Cannot save", output)
        self.assertIn("start-flash-next-frspec.sh", output)
        self.assertIn("No space left on device", output)
        self.assertIn("Nothing was written", output)
        self.assertNotIn("Start it with:", output)
        self.assertEqual(settings.read_bytes(), settings_before)
        self.assertEqual((launch_dir / "run.sh").read_bytes(), run_before)
        self.assertEqual(startup.read_bytes(), startup_before)
        # No half-written new set and no stray folder survives the failure.
        self.assertEqual(
            sorted(p.name for p in launch_dir.parent.iterdir()), [launch_dir.name]
        )
        self.assertEqual(
            sorted(p.name for p in settings.parent.glob("pennyroyal-*.env")),
            [settings.name],
        )

    def test_broken_template_writes_neither_settings_nor_files(self):
        # A checkout whose shipped examples are incomplete cannot be half-saved:
        # the plan can be valid while the generated files are impossible, and
        # this save must then stop without touching the existing file.
        _code, output, _launch_dir, _files = self.run_container_setup()
        settings = saved_settings(output)
        before = settings.read_bytes()
        templates = self.repo / "docker" / "pennyroyal" / "launch"
        real = templates.resolve()
        templates.unlink()
        (templates / "config").mkdir(parents=True)
        for name in ("run.sh", "start-flash-next-frspec.sh"):
            source = real / ("run.sh" if name == "run.sh" else f"config/{name}")
            target = templates / ("run.sh" if name == "run.sh" else f"config/{name}")
            target.write_text(source.read_text())
        try:
            code, output, _dir, _files = self.run_container_setup(
                existing=True,
                before_save=("1",),
                save="",  # save despite the errors
                config_path=settings,
            )
            self.assertEqual(code, 4, output)
            self.assertIn("Cannot write the container launch files", output)
            self.assertIn("Nothing was written", output)
            self.assertEqual(settings.read_bytes(), before)
        finally:
            shutil.rmtree(templates)
            templates.symlink_to(real)


if __name__ == "__main__":
    unittest.main(verbosity=2)
