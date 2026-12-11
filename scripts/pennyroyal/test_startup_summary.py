import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "configs" / "pennyroyal" / "startup-summary.sh"
BASE = "5d1a31074028a16f3fba468ed144125cc1222e18"
LAUNCHERS = (
    "serve-flash-next.sh",
    "serve-flash-next-frspec.sh",
    "serve-qwen38-27b-dflash2.sh",
)


class StartupSummaryTest(unittest.TestCase):
    def summary(self, *args: str, env: dict[str, str] | None = None) -> str:
        command = 'source "$1"; shift; pennyroyal_startup_summary "$@"'
        run_env = os.environ.copy()
        for name in (
            "PENNY_PLE_BACKEND",
            "SGLANG_HICACHE_NIXL_BACKEND_STORAGE_DIR",
            "SGLANG_MM_PREPROCESS_DEVICE",
            "SGLANG_SM120_ONLINE_MXFP8",
            "PENNY_MTP_POLICY",
        ):
            run_env.pop(name, None)
        if env:
            run_env.update(env)
        return subprocess.check_output(
            ["bash", "-c", command, "bash", str(SUMMARY), *args],
            cwd=ROOT,
            env=run_env,
            text=True,
        )

    def test_the_expert_scale_selector_is_reported_as_the_name_the_server_gets(self):
        # One startup selection decides whether a Flash-Next layer's FP8 expert block
        # scales use the default or packed format, so the report has to name it: an operator
        # should read the representation off this line rather than off the recipe.
        base = [
            "serve",
            "--model-path",
            "/models/Flash Next",
            "--speculative-algorithm",
            "NEXTN",
        ]
        default_scales = self.summary(
            *base, "--moe-runner-backend", "flashinfer_sm12x_nvfp4"
        )
        self.assertIn(
            "MoE expert scales: default FP8 (flashinfer_sm12x_nvfp4)", default_scales
        )
        packed = self.summary(
            *base, "--moe-runner-backend", "flashinfer_sm12x_nvfp4_penny"
        )
        self.assertIn(
            "MoE expert scales: packed FP8 (flashinfer_sm12x_nvfp4_penny)", packed
        )
        # A launch on another kernel says so instead of claiming a format it has no.
        other = self.summary(*base, "--moe-runner-backend", "flashinfer_cutlass")
        self.assertIn("not the SM12x kernel", other)

    def test_the_width_policy_is_reported_with_the_width_it_launches(self):
        # One setting selects the policy file and the launch width, and the
        # startup report has to say both, so an operator can see which policy a
        # boot is running on instead of guessing from a filename.
        base = [
            "serve",
            "--model-path",
            "/models/Flash Next",
            "--speculative-algorithm",
            "NEXTN",
            "--speculative-adaptive",
            "--speculative-adaptive-config",
            "/cfg/adaptive-next-fixed-w4.json",
            "--speculative-num-steps=3",
            "--speculative-eagle-topk=1",
            "--speculative-num-draft-tokens=4",
        ]
        output = self.summary(*base, env={"PENNY_MTP_POLICY": "fixed-w4"})
        self.assertIn(
            "draft tokens=4 (policy /cfg/adaptive-next-fixed-w4.json)", output
        )
        self.assertIn("MTP width policy: fixed-w4 (PENNY_MTP_POLICY)", output)
        # Nothing exported (a direct recipe run keeps the qualified default
        # inside the recipe): the line is absent, as it was before the setting.
        self.assertNotIn("MTP width policy", self.summary(*base))
        # DFLASH routes its own widths and never reads the selector, so the
        # routed profile's report says nothing about it either.
        dflash = self.summary(
            "serve",
            "--model-path",
            "/models/Flash Next",
            "--speculative-algorithm",
            "DFLASH",
            "--speculative-adaptive",
            "--speculative-adaptive-config",
            "/cfg/adaptive-dflash2.json",
            "--speculative-num-steps=5",
            "--speculative-num-draft-tokens=6",
            env={"PENNY_MTP_POLICY": "fixed-w4"},
        )
        self.assertIn("DFLASH fixed-width routing", dflash)
        self.assertNotIn("MTP width policy", dflash)

    def test_nextn_frspec_host_ple_cpu_and_quoted_paths(self):
        output = self.summary(
            "serve",
            "--model-path",
            "/models/Flash Next [qualified]",
            "--speculative-algorithm",
            "NEXTN",
            "--speculative-token-map",
            "/maps/token map (v1).json",
            "--tp=2",
            "--kv-cache-dtype=fp8_e4m3",
            "--context-length=524288",
            "--max-total-tokens=824384",
            "--max-running-requests=4",
            "--max-mamba-cache-size=24",
            "--speculative-num-steps=3",
            "--speculative-eagle-topk=1",
            "--speculative-num-draft-tokens=4",
            "--ple-offload-embedding",
            "--enable-hierarchical-cache",
            "--hicache-size=32",
            "--hicache-storage-backend=nixl",
            "--image-processor-backend=sglang",
            env={
                "SGLANG_SM120_ONLINE_MXFP8": "true",
                "SGLANG_MM_PREPROCESS_DEVICE": "cpu",
                "SGLANG_HICACHE_NIXL_BACKEND_STORAGE_DIR": "/cache/NIXL pool [one]",
            },
        )

        self.assertIn(
            "Profile: Qwen3.8 Flash-Next / native NEXTN MTP | TP: 2",
            output,
        )
        self.assertIn("Model: /models/Flash Next [qualified]", output)
        self.assertIn(
            "FR-Spec: on | Online FP8: rowwise FP8 (explicit) | KV dtype: fp8_e4m3",
            output,
        )
        self.assertIn("Context: 524288 tokens | KV cap: 824384", output)
        self.assertIn("Max running requests: 4 | Mamba slots: 24", output)
        self.assertIn("PLE: host RAM | HiCache: true | Host tier: 32 GB", output)
        self.assertIn(
            "Storage backend: nixl | NIXL location: /cache/NIXL pool [one]", output
        )
        self.assertIn("Media preprocessing: CPU (sglang)", output)
        # Without the adaptive flag the widths stay reported as static.
        self.assertNotIn("adaptive", output)

    def test_adaptive_nextn_reports_the_width_policy_not_a_static_width(self):
        output = self.summary(
            "serve",
            "--model-path=/models/next",
            "--speculative-algorithm=NEXTN",
            "--speculative-num-steps=7",
            "--speculative-eagle-topk=1",
            "--speculative-num-draft-tokens=8",
            "--speculative-adaptive",
            "--speculative-adaptive-config=/cfg/adaptive-next.json",
        )
        self.assertIn("Speculation: adaptive MTP up to steps=7", output)
        self.assertIn("draft tokens=8 (policy /cfg/adaptive-next.json)", output)

    def test_nextn_without_frspec_reports_automatic_cap_and_secondary_gpu(self):
        output = self.summary(
            "serve",
            "--model-path=/models/next",
            "--speculative-algorithm=NEXTN",
            "--tp=1",
            "--image-processor-backend=transformers",
            env={"SGLANG_MM_PREPROCESS_DEVICE": "cuda:2"},
        )

        self.assertIn("FR-Spec: off", output)
        self.assertIn("Context: automatic tokens | KV cap: automatic", output)
        self.assertIn("PLE: no host offload requested", output)
        self.assertIn(
            "Media preprocessing: secondary GPU (cuda:2) (transformers)", output
        )

    def test_nextn_reports_the_automatic_rowwise_selection(self):
        # No saved choice: the summary reports the effective behavior the
        # recipes resolved before launching, not a manufactured opt-out.
        output = self.summary(
            "serve",
            "--model-path=/models/next",
            "--speculative-algorithm=NEXTN",
            env={
                "ONLINE_FP8_PRECISION": "rowwise_fp8",
                "SGLANG_MM_PREPROCESS_DEVICE": "cpu",
            },
        )
        self.assertIn("Online FP8: rowwise FP8 (automatic)", output)
        output = self.summary(
            "serve",
            "--model-path=/models/next",
            "--speculative-algorithm=NEXTN",
            env={"SGLANG_MM_PREPROCESS_DEVICE": "cpu"},
        )
        self.assertIn("Online FP8: off (automatic: eligibility not met)", output)

    def test_nextn_nvme_ple_and_main_gpu(self):
        output = self.summary(
            "serve",
            "--model-path",
            "/models/next",
            "--speculative-algorithm",
            "NEXTN",
            "--hicache-storage-backend",
            "nixl",
            env={
                "PENNY_PLE_BACKEND": "nvme",
                "SGLANG_MM_PREPROCESS_DEVICE": "cuda:0",
            },
        )

        self.assertIn("PLE: NVMe (prepared model overlay)", output)
        self.assertIn("Media preprocessing: main GPU (cuda:0)", output)

    def test_dflash_labels_come_from_the_launch_not_the_algorithm(self):
        # PLE and the resident rowwise-FP8 head are launch facts, so a DFLASH
        # launch reports them the same way a NEXTN launch does; the recipe-only
        # 27B default names its profile instead of claiming FR-Spec.
        output = self.summary(
            "serve",
            "--model-path=/models/target model",
            "--speculative-draft-model-path=/models/draft model",
            "--speculative-algorithm=DFLASH",
            "--kv-cache-dtype=fp8_e4m3",
            "--speculative-draft-kv-cache-dtype=fp8_e5m2",
            env={
                "PENNY_PLE_BACKEND": "nvme",
                "SGLANG_SM120_ONLINE_MXFP8": "true",
            },
        )

        self.assertIn("Profile: Qwen3.8-27B / DFlash2 (DFLASH, no FR-Spec)", output)
        self.assertIn("Model: /models/target model", output)
        self.assertIn("Draft model: /models/draft model", output)
        self.assertIn(
            "FR-Spec: off | Online FP8: rowwise FP8 (explicit) | KV dtype: fp8_e4m3",
            output,
        )
        self.assertIn("Draft KV dtype: fp8_e5m2", output)
        self.assertIn("PLE: NVMe (prepared model overlay)", output)

    def test_dflash_routing_and_map_are_named(self):
        # The routed Flash-Next DFlash2 launch: algorithm, FR-Spec map, resident
        # FP8 and PLE all have to be legible in the startup summary.
        output = self.summary(
            "serve",
            "--model-path=/models/next",
            "--speculative-algorithm=DFLASH",
            "--speculative-num-steps=5",
            "--speculative-num-draft-tokens=6",
            "--speculative-adaptive",
            "--speculative-adaptive-config=/cfg/adaptive-dflash2.json",
            "--speculative-token-map=/cfg/frspec/flash-next-64k.pt",
            "--ple-offload-embedding",
            env={
                "PENNYROYAL_PROFILE_LABEL": "Flash-Next NVFP4 + DFlash2 / FR-Spec",
                "ONLINE_FP8_PRECISION": "rowwise_fp8",
            },
        )
        self.assertIn("Profile: Flash-Next NVFP4 + DFlash2 / FR-Spec", output)
        self.assertIn("FR-Spec: on", output)
        self.assertIn("FR-Spec token map: /cfg/frspec/flash-next-64k.pt", output)
        self.assertIn("Online FP8: rowwise FP8 (automatic)", output)
        self.assertIn("PLE: host RAM", output)
        self.assertIn("DFLASH fixed-width routing", output)
        self.assertIn(
            "launch width steps=5 | draft tokens=6; policy /cfg/adaptive-dflash2.json",
            output,
        )
        self.assertNotIn("adaptive MTP", output)

    def test_the_image_preprocessing_cache_is_reported_in_its_own_unit(self):
        # One line per state, and the MiB stated because the two neighbouring
        # budgets are a decimal-GB RAM tier and a GiB disk budget. The shared
        # cache names the directory it will keep artifacts in; a budget on its
        # own says plainly that nothing is shared.
        base = [
            "serve",
            "--model-path",
            "/models/Flash Next",
            "--image-processor-backend",
            "pil",
        ]
        shared = self.summary(
            *base,
            "--mm-preprocess-cache-dir",
            "/dev/shm/mm cache",
            "--mm-preprocess-cache-size-mb",
            "3072",
        )
        self.assertIn(
            "Image preprocessing cache: shared at /dev/shm/mm cache | 3072 MiB "
            "(1 MiB = 1048576 bytes, one budget for the whole directory)",
            shared,
        )
        per_worker = self.summary(*base, "--mm-preprocess-cache-size-mb", "0")
        self.assertIn(
            "Image preprocessing cache: no shared directory | 0 MiB across the "
            "tokenizer workers (0 = off)",
            per_worker,
        )
        off = self.summary(*base)
        self.assertIn(
            "Image preprocessing cache: off (no shared directory and no saved "
            "budget)",
            off,
        )

    def test_all_launcher_argv_match_the_base_exec_blocks(self):
        # The comparison needs the base commit's blobs. A shallow or partial
        # clone may not carry that object at all; say so instead of reporting
        # a recipe regression that never happened.
        probe = subprocess.run(
            ["git", "cat-file", "-t", BASE], cwd=ROOT, capture_output=True, text=True
        )
        if probe.returncode != 0:
            self.skipTest(f"base commit {BASE[:10]} is not available here")
        for launcher in LAUNCHERS:
            with self.subTest(launcher=launcher), tempfile.TemporaryDirectory() as temp:
                temp_root = Path(temp)
                base_capture = temp_root / "base.argv"
                current_capture = temp_root / "current.argv"
                executable_dir = temp_root / "mock executable [dir]"
                executable_dir.mkdir()
                executable = executable_dir / "capture launcher"
                executable.write_text(
                    '#!/usr/bin/env bash\nprintf \'%s\\0\' "$@" > "$CAPTURE_PATH"\n'
                )
                executable.chmod(0o755)

                relative = f"configs/pennyroyal/{launcher}"
                base_source = subprocess.check_output(
                    ["git", "show", f"{BASE}:{relative}"], cwd=ROOT, text=True
                )
                current_source = (ROOT / relative).read_text()
                base_block = self._from_last_line(
                    base_source, 'exec "$SGLANG_EXE" serve'
                )
                current_block = self._from_last_line(
                    current_source, "launch_args=(serve"
                )

                base_argv, base_output = self._run_launch_block(
                    base_block, executable, base_capture
                )
                current_argv, current_output = self._run_launch_block(
                    current_block,
                    executable,
                    current_capture,
                    # The chosen RAM cache size is now a variable the recipe
                    # guards; with no choice made it must expand to the same
                    # qualified literal the base block still hardcodes, so the
                    # two argvs stay byte-identical.
                    hicache_size=self._qualified_hicache_size(current_source),
                )
                self.assertNotIn("Pennyroyal startup — requested settings", base_output)
                self.assertIn("Pennyroyal startup — requested settings", current_output)
                # The approved 3.0 default swaps the Next launchers' static
                # NEXTN 3/1/4 profile for the adaptive one; the accepted 3.2
                # execution stack swaps the loader to FastSafetensors and, for
                # the FR-Spec recipe, names the SM12x NVFP4 target runner; and
                # outside the one memory-fraction value the retained-MTP update
                # is allowed to carry, the two argvs must stay byte-identical.
                self.assertEqual(
                    self._accepted_execution_stack(
                        self._retained_frspec_fraction(
                            self._adaptive_30_default(base_argv), launcher
                        )
                    ),
                    self._accepted_execution_stack(
                        self._retained_frspec_fraction(current_argv, launcher)
                    ),
                )

    # The 3.2 execution stack makes two recorded changes to the Next launch lines
    # over the 3.0 comparison base: it loads with FastSafetensors (the accepted
    # loader, selected in the launcher rather than appended by a host wrapper) and
    # the FR-Spec recipe names the target MoE runner for the target (the
    # unquantized draft keeps flashinfer_cutlass through the runtime's own
    # default). Both are guarded by name in test_penny_recipes.py and
    # test_flashinfer_sm12x_nvfp4_default.py; here they are normalised so the rest
    # of the launch line stays pinned byte-for-byte. The strip is strict: it accepts
    # no runner (base and the plain/27B recipes) or exactly one carrying the kernel
    # this block's topology selects, so a duplicate, a bare flag or a wrong value
    # still fails rather than passing through the removal.
    @classmethod
    def _accepted_execution_stack(cls, argv: list[str]) -> list[str]:
        updated = list(argv)
        if "--load-format" in updated:
            updated[updated.index("--load-format") + 1] = "fastsafetensors"
        positions = [
            i for i, value in enumerate(updated) if value == "--moe-runner-backend"
        ]
        if positions:
            assert len(positions) == 1, f"duplicate --moe-runner-backend in {argv}"
            value = updated[positions[0] + 1]
            assert value in {
                "flashinfer_sm12x_nvfp4",
                "flashinfer_sm12x_nvfp4_penny",
                "flashinfer_cutlass",
            }, f"unexpected target runner {value!r}"
            del updated[positions[0] : positions[0] + 2]
        return updated

    # The FR-Spec native-MTP recipe is the one launcher whose static fraction is
    # an accepted, recorded change rather than a regression: .981 as booted in the
    # v2.3-v3.0.2 records, the measured .97 that the retained-MTP configuration
    # update keeps for it on the topologies booted at it, and the .94 the two-card
    # report ran clean at where .97 died mid-prefill. Any other value still has to
    # match the base argv literally, and the 27B recipe's .92 is never normalised.
    RETAINED_FRSPEC_FRACTIONS = ("0.981", "0.97", "0.94")

    @classmethod
    def _retained_frspec_fraction(cls, argv: list[str], launcher: str) -> list[str]:
        if (
            launcher != "serve-flash-next-frspec.sh"
            or "--mem-fraction-static" not in argv
        ):
            return argv
        at = argv.index("--mem-fraction-static")
        if argv[at + 1] not in cls.RETAINED_FRSPEC_FRACTIONS:
            return argv
        updated = list(argv)
        updated[at + 1] = "<retained native fraction>"
        return updated

    @staticmethod
    def _adaptive_30_default(argv: list[str]) -> list[str]:
        # The intended delta, stated once: launch the approved policy's
        # maximum width (steps 7, draft tokens 8 at topk 1) plus the two
        # adaptive flags right after the draft-token count. The DFlash2
        # profile has no static NEXTN width, so it passes through unchanged.
        if "--speculative-num-steps" not in argv:
            return argv
        at = argv.index("--speculative-num-steps")
        draft_at = argv.index("--speculative-num-draft-tokens")
        assert argv[at + 1] == "3" and argv[draft_at + 1] == "4", argv
        updated = list(argv)
        updated[at + 1] = "7"
        updated[draft_at + 1] = "8"
        updated[draft_at + 2 : draft_at + 2] = [
            "--speculative-adaptive",
            "--speculative-adaptive-config",
            # The fixture names the pinned policy file below.
            "/configs/adaptive policy [approved].json",
        ]
        return updated

    @staticmethod
    def _qualified_hicache_size(current_source: str) -> str:
        import re

        match = re.search(
            r'^HICACHE_SIZE_GB="\$\{PENNY_HICACHE_SIZE_GB:-([0-9]+)\}"$',
            current_source,
            re.MULTILINE,
        )
        if not match:
            raise AssertionError("the recipe lost its qualified HiCache default")
        return match.group(1)

    @staticmethod
    def _from_last_line(source: str, prefix: str) -> str:
        lines = source.splitlines()
        matches = [index for index, line in enumerate(lines) if line.startswith(prefix)]
        if not matches:
            raise AssertionError(f"missing final block starting with {prefix!r}")
        return "\n".join(lines[matches[-1] :]) + "\n"

    def _run_launch_block(
        self,
        block: str,
        executable: Path,
        capture: Path,
        hicache_size: str = "",
    ) -> tuple[list[str], str]:
        scalar_values = {
            "SGLANG_EXE": str(executable),
            # The FR-Spec block execs its launcher with the venv interpreter, so
            # the same recording stub stands in for it; the flags ahead of the
            # '--' separator are dropped below.
            "PYTHON": str(executable),
            "FRSPEC_LAUNCHER": str(ROOT / "scripts/pennyroyal/frspec_launch.py"),
            "SCRIPT_DIR": str(ROOT / "configs" / "pennyroyal"),
            "TARGET_MODEL": "/models/target model [v1]",
            "DRAFT_MODEL": "/models/draft model (small)",
            "TP_SIZE": "2",
            # The extracted block runs in isolation, so the shared helper that
            # derives these never executes: give it the two values this fixture's
            # TP2 selects (the SM12x runner the two-card report measured, the 0.94
            # fraction it was clean at); _accepted_execution_stack verifies and
            # removes the single runner flag the current block emits, and
            # _retained_frspec_fraction the one fraction a topology moves.
            "PENNY_MOE_RUNNER_BACKEND": "flashinfer_sm12x_nvfp4",
            "PENNY_MEM_FRACTION_STATIC": "0.94",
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
            "MAMBA_TRACK_INTERVAL": "256",
            # The Next recipes read these from request-capacity.sh, whose
            # defaults are the literals the older block still hardcodes, so
            # giving the fixture the same values compares identical argv.
            "MAX_RUNNING_REQUESTS": "4",
            "MAX_MAMBA_CACHE_SIZE": "24",
            # The integrated release sources this unchanged default separately.
            "DEFAULT_CHAT_TEMPLATE_KWARGS": '{"enable_thinking":true,"preserve_thinking":true,"reasoning_effort":"medium"}',
            "NIXL_CONFIG": "/configs/NIXL config [qualified].json",
            "CHAT_TEMPLATE": "/templates/chat template (tools).jinja",
            "IMAGE_PROCESSOR_BACKEND": "sglang",
            # An ambient operator export must not rename the baseline the block
            # comparison expects; the empty string resolves to the qualified
            # default so the launch line stays unchanged.
            "SERVED_MODEL_NAME": "",
            "TOKEN_MAP": "/maps/token map [FR Spec].npy",
            "ADAPTIVE_CONFIG": "/configs/adaptive policy [approved].json",
            # The launch width comes from the shared width selector, which the
            # extracted block cannot source; these are the values tiered (the
            # qualified default) resolves to, and the block-level comparison is
            # of the launch line itself. PENNY_MTP_POLICY's three widths are
            # covered by test_penny_recipes.MTPPolicySelectionTests and the real
            # launches in test/registered/unit/pennyroyal.
            "PENNY_MTP_SPEC_STEPS": "7",
            "PENNY_MTP_DRAFT_TOKENS": "8",
            "DRAFT_TOKENS": "8",
            "DRAFT_WINDOW_SIZE": "32",
        }
        if hicache_size:
            scalar_values["HICACHE_SIZE_GB"] = hicache_size
        lines = ["set -euo pipefail"]
        lines.extend(
            f"{name}={shlex.quote(value)}" for name, value in scalar_values.items()
        )
        lines.extend(
            (
                # The extracted blocks end with the shared startup summary, so
                # the fixture loads that library: without it the current blocks
                # fail on a missing function, and with it the summary output the
                # recipes promise is what this check observes.
                f"source {shlex.quote(str(SUMMARY))}",
                # No KV-token preset any more: an unset cap expands to nothing in
                # the extracted blocks, so the comparison covers the real default
                # launch. The explicit-cap path is checked by the recipe
                # launches in test_request_capacity.py and
                # test_frspec_kv_capacity.py.
                "TOKEN_CAP_ARGS=()",
                # The FR-Spec recipe's launcher flags: the entry the recipe builds
                # before it adds the namespace group. Their values are the
                # launcher's own contract (scripts/pennyroyal/test_frspec_launch.py)
                # and are cut from the captured argv below, so the comparison stays
                # what it always was: the server's own launch line.
                'LAUNCHER_ARGS=(--tp-size "$TP_SIZE")',
                # The optional image preprocessing cache expands to nothing when
                # the pair is unset, which is the default launch this comparison
                # is about; the flag pairs themselves are launched for real in
                # test/registered/unit/pennyroyal/test_prebuilt_container_launch.py.
                "PENNY_MM_PREPROCESS_CACHE_ARGS=()",
                "PLE_ARGS=(--ple-offload-embedding)",
                # The disk tier is on by default, and the recipe now keeps the
                # three NIXL FILE storage-backend arguments in one guarded array
                # (see the NIXL=on/off switch). Stating them here the way the
                # recipe does keeps the comparison against the base block honest:
                # an empty array would silently drop the disk tier from the
                # current argv and the two lists could never match.
                "HICACHE_STORAGE_ARGS=(--hicache-storage-backend nixl "
                "--hicache-storage-prefetch-policy timeout "
                '--hicache-storage-backend-extra-config "@$NIXL_CONFIG")',
                f"export CAPTURE_PATH={shlex.quote(str(capture))}",
                block,
            )
        )
        result = subprocess.run(
            ["bash"],
            cwd=ROOT,
            input="\n".join(lines),
            text=True,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        payload = capture.read_bytes()
        self.assertTrue(payload.endswith(b"\0"))
        argv = [item.decode() for item in payload[:-1].split(b"\0")]
        if argv and argv[0] != "serve" and "--" in argv:
            argv = argv[argv.index("--") + 1 :]
        return argv, result.stdout


if __name__ == "__main__":
    unittest.main()
