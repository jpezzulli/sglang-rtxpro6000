"""CPU-only checks that the approved fixed Next width policy reaches every
public Flash-Next launch path and the generated container setup.

The runtime implements adaptive speculative decoding behind the existing
--speculative-adaptive flags; these checks propagate nothing themselves. They
pin what the shipped recipes and configurator must say, so a launch file that
still selects the old static steps=3/draft_tokens=4 profile, a cache namespace
that cannot see the adaptive policy, or a stale default image fails here
before an ordinary user discovers it at a server boot.
"""

import hashlib
import shlex
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs" / "pennyroyal"
LAUNCH = ROOT / "docker" / "pennyroyal" / "launch"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import penny_config as pc  # noqa: E402

# The qualified tiered policy (the unchanged 3.1.1 default); every Next launcher
# reaches it through configs/pennyroyal/mtp-policy.sh, which carries the approved
# identity of each selectable policy.
ADAPTIVE_NEXT_SHA256 = (
    "3edaa87d66f535caae0bddb8f457f03fce0f6dc1f4e8091b20495a0dc9da41fb"
)
# The v3.0.2 acceptance-adaptive policy, restored byte-for-byte from that tag as
# the `adaptive` choice rather than re-typed.
ADAPTIVE_NEXT_V302_SHA256 = (
    "658158c29d2de8d2ee9c58ea8e7ac68a2dc70dd1ac1c46642e0a4302b798728f"
)
# The narrowest policy: W4 at every concurrency, launched at steps 3.
ADAPTIVE_NEXT_FIXED_W4_SHA256 = (
    "51644008674cd048adda2a38355a8302a032ce31c7f7d9dd9319b5cd4c3db3cd"
)
RELEASED_IMAGE = "ghcr.io/jpezzulli/sglang-rtxpro6000:v3.2.2"
TOKEN_MAP_SHA256 = "becfa41d394b86c26c632bea8f3c6ea64bbb76d7b238d8673c06afae21269f25"
# The approved fixed width-routing policy for the Flash-Next DFlash2 profile:
# one candidate per tier, block 6 at batch 1 and block 4 at batch 2 or more.
ADAPTIVE_DFLASH2_SHA256 = (
    "596024aff550d363a8b25ec5b7b6f5bd9e375f5856c53e341fd4f186b791ae1a"
)

NEXT_LAUNCHERS = (
    CONFIGS / "serve-flash-next-frspec.sh",
    CONFIGS / "serve-flash-next.sh",
    LAUNCH / "config" / "start-flash-next-frspec.sh",
    LAUNCH / "config" / "start-flash-next.sh",
)
FRSPEC_LAUNCHERS = (
    CONFIGS / "serve-flash-next-frspec.sh",
    LAUNCH / "config" / "start-flash-next-frspec.sh",
)
PLAIN_LAUNCHERS = (
    CONFIGS / "serve-flash-next.sh",
    LAUNCH / "config" / "start-flash-next.sh",
)


class AdaptiveLaunchRecipeTest(unittest.TestCase):
    def text(self, path: Path) -> str:
        self.assertTrue(path.is_file(), f"launch recipe missing: {path}")
        return path.read_text()

    def test_the_shipped_policy_is_the_approved_file(self):
        policy = CONFIGS / "adaptive-next.json"
        digest = hashlib.sha256(policy.read_bytes()).hexdigest()
        self.assertEqual(digest, ADAPTIVE_NEXT_SHA256)

    def test_every_next_launcher_adaptive_widths_the_launch(self):
        for launcher in NEXT_LAUNCHERS:
            text = self.text(launcher)
            with self.subTest(launcher=str(launcher)):
                # One setting picks the policy file AND the launch width that can
                # carry it, so the pair cannot drift apart between a native
                # recipe and its mounted copy: both read them from the selector.
                self.assertRegex(text, r'source ".*/mtp-policy\.sh"')
                self.assertIn('--speculative-num-steps "$PENNY_MTP_SPEC_STEPS"', text)
                self.assertIn("--speculative-eagle-topk 1", text)
                self.assertIn(
                    '--speculative-num-draft-tokens "$PENNY_MTP_DRAFT_TOKENS"', text
                )
                self.assertIn("--speculative-adaptive", text)
                self.assertIn('--speculative-adaptive-config "$ADAPTIVE_CONFIG"', text)
                # No launcher states a width of its own any more, and none keeps
                # the old static 3/4 launch line: the policy file does that now.
                self.assertNotIn("--speculative-num-steps 3", text)
                self.assertNotIn("--speculative-num-draft-tokens 4", text)

    def test_the_three_shipped_policies_keep_their_exact_bytes(self):
        # The shared helper is the one copy of the selection table, and the
        # digests below record the shipped content of each policy file: the
        # current default and the asset restored from the v3.0.2 tag byte for
        # byte. They are a review record, not a boot gate (see
        # test_an_edited_policy_changes_identity_not_the_boot_decision).
        import json

        approved = {
            "adaptive-next.json": ADAPTIVE_NEXT_SHA256,
            "adaptive-next-v3.0.2.json": ADAPTIVE_NEXT_V302_SHA256,
            "adaptive-next-fixed-w4.json": ADAPTIVE_NEXT_FIXED_W4_SHA256,
        }
        for asset, digest in approved.items():
            with self.subTest(asset=asset):
                data = json.loads((CONFIGS / asset).read_text())
                # Keys are batch-size floors; no adaptation knobs beyond them may
                # appear in a policy that is described as fixed routing.
                self.assertEqual(
                    sorted(key for key in data if not key.startswith("_")), ["1", "2"]
                )
                self.assertEqual(
                    hashlib.sha256((CONFIGS / asset).read_bytes()).hexdigest(), digest
                )
        self.assertEqual(
            json.loads((CONFIGS / "adaptive-next.json").read_text())["1"][
                "candidate_steps"
            ],
            [7],
        )
        self.assertEqual(
            json.loads((CONFIGS / "adaptive-next.json").read_text())["2"][
                "candidate_steps"
            ],
            [3],
        )
        v302 = json.loads((CONFIGS / "adaptive-next-v3.0.2.json").read_text())
        # The 3.0.2 policy is the EMA one: two C1 candidates plus its hold and
        # backoff, unchanged, and C2+ still W4.
        self.assertEqual(v302["1"]["candidate_steps"], [3, 7])
        self.assertEqual(v302["1"]["switch_grace_batches"], 40)
        self.assertEqual(v302["1"]["max_grace_batches"], 80)
        self.assertEqual(v302["2"]["candidate_steps"], [3])
        fixed = json.loads((CONFIGS / "adaptive-next-fixed-w4.json").read_text())
        self.assertEqual(fixed["1"]["candidate_steps"], [3])
        self.assertEqual(fixed["2"]["candidate_steps"], [3])

    def test_the_selector_and_the_configurator_agree(self):
        # penny_config describes the same table for --show-config, the wizard and
        # the generated launch files. Run the helper for real, in bash, and
        # compare: a copy that drifted would show a policy the launch never runs.
        import re
        import subprocess

        helper = CONFIGS / "mtp-policy.sh"
        self.assertTrue(helper.is_file())
        for name in ("tiered", "adaptive", "fixed-w4", ""):
            with self.subTest(policy=name):
                script = (
                    f'export PENNY_MTP_POLICY="{name}"'
                    if name
                    else "unset PENNY_MTP_POLICY"
                )
                out = subprocess.run(
                    [
                        "bash",
                        "-c",
                        f'{script}; source "{helper}" && printf "%s %s %s %s\\n" '
                        '"$PENNY_MTP_POLICY" "$PENNY_MTP_POLICY_FILE" '
                        '"$PENNY_MTP_SPEC_STEPS" "$PENNY_MTP_DRAFT_TOKENS"',
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout.split()
                chosen = name or "tiered"
                asset, steps, draft_tokens = pc.MTP_POLICY_SPEC[chosen]
                self.assertEqual(out, [chosen, asset, steps, draft_tokens])
        refused = subprocess.run(
            ["bash", "-c", f'source "{helper}"'],
            env={"PENNY_MTP_POLICY": "w6", "PATH": "/usr/bin:/bin"},
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn(
            "PENNY_MTP_POLICY must be tiered, adaptive or fixed-w4", refused.stderr
        )
        # And the table is complete: nothing in the helper that the configurator
        # does not know about, or the reverse.
        named = set(re.findall(r"PENNY_MTP_POLICY_FILE=(\S+)", helper.read_text()))
        self.assertEqual(named, {spec[0] for spec in pc.MTP_POLICY_SPEC.values()})

    def test_every_next_launcher_pins_the_policy_in_the_namespace(self):
        for launcher in NEXT_LAUNCHERS:
            text = self.text(launcher)
            with self.subTest(launcher=str(launcher)):
                # The runtime policy file is an image/repo asset, never a
                # copy of the host-mounted config directory.
                self.assertRegex(
                    text, r'source ".*(IMAGE_CONFIGS|SCRIPT_DIR)/mtp-policy\.sh"'
                )
                self.assertIn('--field "speculative_adaptive=true"', text)
                self.assertRegex(
                    text, r'--field "speculative_adaptive[a-z_]*_sha256=\$ADAPTIVE'
                )
                # Namespace fields follow the launch line, so an incompatible
                # old namespace can never alias the adaptive one. The approved
                # identities themselves live in the shared selector, once.
                self.assertIn(
                    '--field "speculative_num_steps=$PENNY_MTP_SPEC_STEPS"', text
                )
                self.assertIn(
                    '--field "speculative_num_draft_tokens=$PENNY_MTP_DRAFT_TOKENS"',
                    text,
                )
                # The hash is namespace identity and nothing else: no launcher and
                # not the shared selector carries a POLICY checksum to refuse a
                # boot with (3.1.1 compared one hard-coded hash, which could not
                # survive a second supported policy). The FR-Spec map is hashed the
                # same way now: the native recipe names the digest it reads rather
                # than a literal one, and only the published mounted copy still
                # compares that literal.
                text_of = {
                    "launcher": text,
                    "selector": self.text(CONFIGS / "mtp-policy.sh"),
                }
                for label, body in text_of.items():
                    for digest in (
                        ADAPTIVE_NEXT_SHA256,
                        ADAPTIVE_NEXT_V302_SHA256,
                        ADAPTIVE_NEXT_FIXED_W4_SHA256,
                    ):
                        self.assertNotIn(digest, body, (launcher, label))
                    self.assertNotIn('[[ "$ADAPTIVE_SHA" ==', body, (launcher, label))

    def test_an_edited_policy_changes_identity_not_the_boot_decision(self):
        # A harmless edit to a bundled policy (a different comment) must not stop
        # a launch: the file's hash is what separates cache identities, so the
        # edit shows up as a fresh namespace instead of a checksum refusal.
        import json
        import shutil
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory() as temp:
            assets = Path(temp) / "configs"
            shutil.copytree(CONFIGS, assets)
            policy = assets / "adaptive-next.json"
            before = hashlib.sha256(policy.read_bytes()).hexdigest()
            data = json.loads(policy.read_text())
            data["_comment"] = ["an operator note"]
            policy.write_text(json.dumps(data, indent=2) + "\n")
            self.assertNotEqual(hashlib.sha256(policy.read_bytes()).hexdigest(), before)

            def resolve(policy_name: str) -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    [
                        "bash",
                        "-c",
                        'source "$1" && printf "%s %s %s %s\\n" '
                        '"$ADAPTIVE_CONFIG" "$PENNY_MTP_POLICY" '
                        '"$ADAPTIVE_SHA" "$PENNY_MTP_SPEC_STEPS"',
                        "bash",
                        str(assets / "mtp-policy.sh"),
                    ],
                    capture_output=True,
                    text=True,
                    env={"PENNY_MTP_POLICY": policy_name, "PATH": "/usr/bin:/bin"},
                )

            edited = resolve("tiered")
            self.assertEqual(edited.returncode, 0, edited.stderr)
            config, name, digest, steps = edited.stdout.split()
            self.assertEqual(name, "tiered")
            self.assertEqual(steps, "7")
            self.assertEqual(Path(config), assets / "adaptive-next.json")
            self.assertEqual(digest, hashlib.sha256(policy.read_bytes()).hexdigest())
            self.assertNotEqual(digest, ADAPTIVE_NEXT_SHA256)
            # The other selections still resolve from the same edited copy, and a
            # missing policy file is still named rather than guessed.
            (assets / "adaptive-next-fixed-w4.json").unlink()
            refused = resolve("fixed-w4")
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("MTP width policy is missing or unreadable", refused.stderr)

    def test_frspec_keeps_the_map_and_its_pinned_copy_of_the_digest(self):
        # The mounted release copy keeps the digest comparison the published
        # workflow booted with. The native recipe hands the map to its launcher
        # instead: the bundled file is the supported map, so its digest goes
        # into the cache namespace as it stands (a different map is a different
        # cache root, not a refused boot) and the running server is what
        # validates the token IDs. Both paths still say plainly when the map or
        # the checkpoint tokenizer is not there to launch with.
        for launcher in FRSPEC_LAUNCHERS:
            text = self.text(launcher)
            with self.subTest(launcher=str(launcher)):
                self.assertIn("--speculative-token-map", text)
                self.assertIn('[[ -f "$TOKEN_MAP" ]]', text)
                self.assertIn("tokenizer.json", text)
        pinned = self.text(LAUNCH / "config" / "start-flash-next-frspec.sh")
        self.assertIn(TOKEN_MAP_SHA256, pinned)
        recipe = self.text(CONFIGS / "serve-flash-next-frspec.sh")
        self.assertNotIn(TOKEN_MAP_SHA256, recipe)
        self.assertIn('--token-map "$TOKEN_MAP"', recipe)
        self.assertNotIn("tokenizer differs", recipe)

    def test_every_frspec_launcher_selects_the_target_runner_by_topology(self):
        # The accepted 3.2.1 server reports moe_runner_backend=flashinfer_sm12x_nvfp4_penny
        # on the single-GPU FR-Spec launch. SM12x admits the unsharded layer and the
        # ordinary two-way MoE TP shard and
        # nothing wider, so the recipe and its mounted copy must still choose the
        # kernel once from TP_SIZE through the shared helper: the SM12x family at TP1
        # (packed) and at the two-rank launch (prepared), the incumbent CUTLASS kernel
        # above it. A literal
        # --moe-runner-backend here would launch-break TP3 and wider.
        helper = self.text(CONFIGS / "qfn-execution.sh")
        self.assertIn("${requested:-flashinfer_sm12x_nvfp4_penny}", helper)
        self.assertIn("PENNY_MOE_RUNNER_BACKEND=flashinfer_cutlass", helper)
        for launcher in FRSPEC_LAUNCHERS:
            text = self.text(launcher)
            with self.subTest(launcher=str(launcher)):
                self.assertIn('pennyroyal_frspec_moe_runner "$TP_SIZE"', text)
                self.assertIn('--moe-runner-backend "$PENNY_MOE_RUNNER_BACKEND"', text)
        # Exactly one runner flag per FR-Spec launch line, TP1 and TP2 resolved once.
        self.assertEqual(
            self._resolve_execution("1", {})["runner"], "flashinfer_sm12x_nvfp4_penny"
        )
        self.assertEqual(
            self._resolve_execution("2", {})["runner"], "flashinfer_sm12x_nvfp4"
        )

    def test_the_plain_next_launcher_leaves_the_runner_to_auto(self):
        # The Fast Startup alternative is the existing alternate CUTLASS path: it
        # names no runner and lets SM120 auto-resolution pick flashinfer_cutlass, so
        # it earns no FR-Spec / SM12x qualification claim at any topology.
        for launcher in PLAIN_LAUNCHERS:
            text = self.text(launcher)
            with self.subTest(launcher=str(launcher)):
                self.assertNotIn("--moe-runner-backend", text)

    def test_every_next_launcher_selects_the_accepted_loader(self):
        # The accepted native server loads with FastSafetensors; the maintained
        # launchers select it directly so a distinct install on the supported
        # platform needs no host-specific wrapper appending --load-format. The
        # retired DFlash2/27B recipes keep their own loader and are untouched.
        for launcher in NEXT_LAUNCHERS:
            text = self.text(launcher)
            with self.subTest(launcher=str(launcher)):
                self.assertIn("--load-format fastsafetensors", text)
                self.assertNotIn("--load-format safetensors", text)

    WIDE_FLAGS = (
        "QWEN_J_WIDE_FP8LIN",
        "QWEN_EP_HC_WIDE",
        "QWEN_I_WIDE_LMHEAD",
        "QWEN_A_MQA_DEC_GRP",
    )

    def _execution_script(
        self,
        tp: str,
        preset: dict[str, str],
        profile: str = "frspec",
        profile_fraction: str | None = None,
    ) -> str:
        helper = CONFIGS / "qfn-execution.sh"
        self.assertTrue(helper.is_file(), f"execution helper missing: {helper}")
        names = " ".join(self.WIDE_FLAGS)
        controlled = tuple(self.WIDE_FLAGS) + (
            "PENNY_MOE_RUNNER_BACKEND",
            "PENNY_MEM_FRACTION_STATIC",
        )
        prelude = "; ".join(
            [f"unset {name}" for name in controlled]
            + [f"export {name}={shlex.quote(value)}" for name, value in preset.items()]
        )
        # set -e and separate statements, exactly as both FR-Spec entry points call
        # the helpers, so a refusal is this shell's exit status and not whatever the
        # reporting printf after it happens to return. The profile argument is the
        # caller's claim, and the empty form is the call the plain recipe and a
        # retained older FR-Spec copy make.
        claim = f" {profile}" if profile else ""
        # The fraction argument is the caller's own claim: omitted is the single-arg
        # call both FR-Spec entry points make, "" is a blank one that must fall back,
        # and a number is an explicit profile fraction that must be honoured at TP1.
        fraction_claim = ""
        if profile_fraction is not None:
            fraction_claim = f" {shlex.quote(profile_fraction)}"
        return (
            f'set -euo pipefail; {prelude}; source "{helper}"; '
            f"pennyroyal_select_wide_verify {tp}{claim}; "
            f"pennyroyal_frspec_moe_runner {tp}{claim}; "
            f"pennyroyal_frspec_mem_fraction {tp}{fraction_claim}; "
            "for name in " + names + '; do printf "%s=%s " "$name" '
            '"${!name-__absent__}"; done; '
            'printf "runner=%s " "$PENNY_MOE_RUNNER_BACKEND"; '
            'printf "fraction=%s" "$PENNY_MEM_FRACTION_STATIC"; echo'
        )

    def _resolve_execution(
        self, tp: str, preset: dict[str, str], profile: str = "frspec"
    ) -> dict[str, str]:
        """Run both selectors and report the flags plus the chosen runner value.

        A flag the helper left out of the environment is reported as __absent__ (a
        topology with no qualified default), not as an empty string.
        """
        import subprocess

        run = subprocess.run(
            ["bash", "-c", self._execution_script(tp, preset, profile), "bash"],
            capture_output=True,
            text=True,
            check=False,
        )
        # A selector that refuses is a refused launch: both FR-Spec entry points
        # call it under `set -e`, long before their exec line.
        self.assertEqual(run.returncode, 0, run.stderr)
        resolved = dict(pair.split("=", 1) for pair in run.stdout.split())
        result = {name: resolved[name] for name in self.WIDE_FLAGS}
        result["runner"] = resolved["runner"]
        return result

    def _resolve_fraction(
        self,
        tp: str,
        preset: dict[str, str] = {},
        profile: str = "frspec",
        profile_fraction: str | None = None,
    ) -> str:
        """The static memory fraction one topology selects, and nothing else."""
        import subprocess

        run = subprocess.run(
            [
                "bash",
                "-c",
                self._execution_script(tp, preset, profile, profile_fraction),
                "bash",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        resolved = dict(pair.split("=", 1) for pair in run.stdout.split())
        return resolved["fraction"]

    def _refused_execution(self, tp: str, value: str, profile: str = "frspec") -> str:
        """One TP2 runner value the selector must refuse, and what it says."""
        import subprocess

        run = subprocess.run(
            [
                "bash",
                "-c",
                self._execution_script(
                    tp, {"PENNY_MOE_RUNNER_BACKEND": value}, profile
                ),
                "bash",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(run.returncode, 0, (value, run.stdout))
        self.assertNotIn("runner=", run.stdout, "the selector printed a choice anyway")
        return run.stderr

    def test_the_wide_verify_paths_default_on_where_they_are_measured(self):
        qualified = {name: "1" for name in self.WIDE_FLAGS}
        # Supported single-GPU QFN launch: the qualified paths default on.
        self.assertEqual(
            {
                k: v
                for k, v in self._resolve_execution("1", {}).items()
                if k != "runner"
            },
            qualified,
        )
        # An operator's own value is never overwritten, in either direction.
        resolved = self._resolve_execution(
            "1", {"QWEN_J_WIDE_FP8LIN": "0", "QWEN_A_MQA_DEC_GRP": "1"}
        )
        self.assertEqual(
            {k: v for k, v in resolved.items() if k != "runner"},
            {**qualified, "QWEN_J_WIDE_FP8LIN": "0"},
        )
        # The two-rank launch has its own field report, so the same four paths
        # default on there too, and a single lever is still an opt-out the runtime
        # honours by name (HC MIX2 runs over its 17..64 rows there, guarded in the
        # runtime rather than by the launcher).
        self.assertEqual(
            {
                k: v
                for k, v in self._resolve_execution("2", {}).items()
                if k != "runner"
            },
            qualified,
        )
        self.assertEqual(
            {
                k: v
                for k, v in self._resolve_execution(
                    "2", {"QWEN_EP_HC_WIDE": "0"}
                ).items()
                if k != "runner"
            },
            {**qualified, "QWEN_EP_HC_WIDE": "0"},
        )
        # A topology neither build carried: no wide flag is exported, so the runtime
        # keeps its untouched-shape fallback rather than a default from a narrower
        # launch landing on it. A named lever is still read at any topology, and the
        # runner is the control's either way.
        absent = {name: "__absent__" for name in self.WIDE_FLAGS}
        self.assertEqual(
            {
                k: v
                for k, v in self._resolve_execution("4", {}).items()
                if k != "runner"
            },
            absent,
        )
        self.assertEqual(
            self._resolve_execution("4", {"QWEN_EP_HC_WIDE": "1"}),
            {
                **absent,
                "QWEN_EP_HC_WIDE": "1",
                "runner": "flashinfer_cutlass",
            },
        )

    def test_the_frspec_static_fraction_follows_the_measured_topology(self):
        # The FR-Spec launch defaults to 0.9733, the candidate default for the
        # single device, and
        # keeps the 0.97 it has carried on every wider launch. The two-rank recipe is
        # the exception the field report named: the same image at 0.97 died on the
        # rank with less headroom during a second cold prefill and ran the whole
        # bench at 0.94, once the SM12x runner and the wide levers became resident
        # on both. A blank argument falls back to that topology default exactly as an
        # omitted one does, and a nonempty one is the caller's own -- honoured at TP1
        # and the wider launches, but still overridden by the two-rank 0.94. Only
        # those cases move, and only the FR-Spec launchers read the selection -- the
        # plain native-MTP recipe keeps its own 0.981.
        self.assertEqual(self._resolve_fraction("1"), "0.9733")
        self.assertEqual(self._resolve_fraction("1", profile_fraction=""), "0.9733")
        self.assertEqual(self._resolve_fraction("2"), "0.94")
        self.assertEqual(self._resolve_fraction("2", profile_fraction="0.961"), "0.94")
        self.assertEqual(self._resolve_fraction("1", profile_fraction="0.961"), "0.961")
        self.assertEqual(self._resolve_fraction("3", profile_fraction="0.961"), "0.961")
        for tp in ("3", "4", "8"):
            with self.subTest(tp=tp):
                self.assertEqual(self._resolve_fraction(tp), "0.97")
        for launcher in FRSPEC_LAUNCHERS:
            text = self.text(launcher)
            with self.subTest(launcher=str(launcher)):
                self.assertIn('pennyroyal_frspec_mem_fraction "$TP_SIZE"', text)
                self.assertIn(
                    '--mem-fraction-static "$PENNY_MEM_FRACTION_STATIC"', text
                )
                self.assertNotIn("--mem-fraction-static 0.", text)
                # The two-rank promotion is claimed by name, at both entry points.
                self.assertIn('pennyroyal_select_wide_verify "$TP_SIZE" frspec', text)
                self.assertIn('pennyroyal_frspec_moe_runner "$TP_SIZE" frspec', text)

    # The tested internal group of the qualified single-device FR-Spec launch:
    # nine switches defaulting on, and the sampler directory defaulting to the
    # shipped resolution, all selected by one helper for one eligible launch.
    TESTED_NAMES = (
        "SGLANG_PENNY_M16_BOTH",
        "SGLANG_PENNY_GDN_BA_C1",
        "SGLANG_PENNY_GDN_BA_C2",
        "SGLANG_PENNY_QSA_DIRECT",
        "SGLANG_QSA_META_PAGE_PARALLEL",
        "SGLANG_PENNY_SHARE_MOE_4096",
        "SGLANG_PENNY_EARLY_DRAFT_SHARE",
        "SGLANG_TRITON_PDL",
        "SGLANG_ADAPTIVE_TARGET_AUTOTUNE",
        "SGLANG_PENNY_W4_SAMPLER_DIR",
    )

    def _tested_settings(
        self, tp: str, preset: dict[str, str] = {}, policy: str | None = "fixed-w4"
    ) -> tuple[dict[str, str], int]:
        """The group and report-flag count one selection leaves behind.

        The runner is resolved exactly as both FR-Spec entry points resolve it,
        the policy is the caller's resolved value (None names nothing at all),
        and the settings helper answers for the launch line. A name the helper
        exported is reported as its value; one it left alone as __absent__.
        """
        import subprocess

        helper = CONFIGS / "qfn-execution.sh"
        controlled = self.TESTED_NAMES + (
            "PENNY_MTP_POLICY",
            "PENNY_MOE_RUNNER_BACKEND",
        )
        prelude = "; ".join(
            [f"unset {name}" for name in controlled]
            + [f"export {name}={shlex.quote(value)}" for name, value in preset.items()]
            + (
                []
                if policy is None
                else [f"export PENNY_MTP_POLICY={shlex.quote(policy)}"]
            )
        )
        script = (
            f'set -euo pipefail; {prelude}; source "{helper}"; '
            f"pennyroyal_frspec_moe_runner {tp} frspec; "
            f"pennyroyal_frspec_tested_settings {tp}; "
            "for name in "
            + " ".join(self.TESTED_NAMES)
            + '; do printf "%s=%s " "$name" '
            '"${!name-__absent__}"; done; '
            'printf "flags=%s" "${#PENNY_FRSPEC_TESTED_ARGS[@]}"'
        )
        run = subprocess.run(
            ["bash", "-c", script, "bash"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        resolved = dict(pair.split("=", 1) for pair in run.stdout.split())
        group = {name: resolved[name] for name in self.TESTED_NAMES}
        return group, int(resolved["flags"])

    def _resolved_capacity(self, tp: str, preset: dict[str, str] = {}) -> str:
        """Capacity and policy as a FR-Spec launch reads them after the defaults.

        The shipped call order verbatim: the defaults first, then the real
        request-capacity.sh and mtp-policy.sh, so this is the answer a launch
        line and a cache namespace would be built from.
        """
        import subprocess

        helper = CONFIGS / "qfn-execution.sh"
        controlled = (
            "MAX_RUNNING_REQUESTS",
            "MAX_MAMBA_CACHE_SIZE",
            "PENNY_MTP_POLICY",
        )
        prelude = "; ".join(
            [f"unset {name}" for name in controlled]
            + [f"export {name}={shlex.quote(value)}" for name, value in preset.items()]
        )
        script = (
            f'set -euo pipefail; {prelude}; source "{helper}"; '
            f"pennyroyal_frspec_tp1_defaults {tp}; "
            f'source "{CONFIGS}/request-capacity.sh"; '
            f'source "{CONFIGS}/mtp-policy.sh"; '
            'printf "%s %s %s" "$MAX_RUNNING_REQUESTS" "$MAX_MAMBA_CACHE_SIZE" '
            '"$PENNY_MTP_POLICY"'
        )
        run = subprocess.run(
            ["bash", "-c", script, "bash"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        return run.stdout

    def test_the_single_device_capacity_and_width_default_once_per_topology(self):
        # The pair and width this candidate qualified at on the single device,
        # chosen before the capacity file and the policy selector so the launch
        # line, the hashes and the NIXL identity are all derived from one
        # decision. Every other topology keeps those files' own fallbacks -- TP2
        # stays tiered 4/24 -- and an explicit value, blank or kept from a
        # retained startup file, is never replaced by a default.
        self.assertEqual(self._resolved_capacity("1"), "7 36 fixed-w4")
        # The exported-blank form a Compose passthrough or a blank settings line
        # produces: 'not chosen', exactly like an unset name.
        self.assertEqual(
            self._resolved_capacity(
                "1",
                {
                    "MAX_RUNNING_REQUESTS": "",
                    "MAX_MAMBA_CACHE_SIZE": "",
                    "PENNY_MTP_POLICY": "",
                },
            ),
            "7 36 fixed-w4",
        )
        self.assertEqual(
            self._resolved_capacity(
                "1",
                {
                    "MAX_RUNNING_REQUESTS": "4",
                    "MAX_MAMBA_CACHE_SIZE": "24",
                    "PENNY_MTP_POLICY": "adaptive",
                },
            ),
            "4 24 adaptive",
        )
        for tp in ("2", "3", "8"):
            with self.subTest(tp=tp):
                self.assertEqual(self._resolved_capacity(tp), "4 24 tiered")
        # And both FR-Spec entry points make that call ahead of both files.
        for launcher in FRSPEC_LAUNCHERS:
            text = self.text(launcher)
            with self.subTest(launcher=str(launcher)):
                self.assertLess(
                    text.index("pennyroyal_frspec_tp1_defaults"),
                    text.index("request-capacity.sh"),
                )
                self.assertLess(
                    text.index("pennyroyal_frspec_tp1_defaults"),
                    text.index("mtp-policy.sh"),
                )

    def test_the_tested_settings_follow_only_the_qualified_selection(self):
        # One eligible launch: the single device, the packed runner and the
        # fixed W4 width together. The nine names default on and the sampler
        # directory defaults to the shipped resolution; every other selection --
        # tiered or adaptive width, the default-scales runner, any wider TP --
        # exports none of the group and adds neither report flag. An explicit
        # developer value survives in either direction, and a blank is 'not
        # chosen' like every other launch default here.
        eligible = {name: "1" for name in self.TESTED_NAMES} | {
            "SGLANG_PENNY_W4_SAMPLER_DIR": "package"
        }
        group, flags = self._tested_settings("1")
        self.assertEqual(group, eligible)
        self.assertEqual(flags, 2)
        absent = {name: "__absent__" for name in self.TESTED_NAMES}
        for label, args in {
            "tiered": {"policy": "tiered"},
            "adaptive": {"policy": "adaptive"},
            "unset policy": {"policy": None},
            "raw runner": {
                "preset": {"PENNY_MOE_RUNNER_BACKEND": "flashinfer_sm12x_nvfp4"}
            },
            "cutlass runner": {
                "preset": {"PENNY_MOE_RUNNER_BACKEND": "flashinfer_cutlass"}
            },
        }.items():
            with self.subTest(opt_out=label):
                group, flags = self._tested_settings("1", **args)
                self.assertEqual(group, absent, label)
                self.assertEqual(flags, 0, label)
        for tp in ("2", "3"):
            with self.subTest(tp=tp):
                # Wider than the single device the group was measured on: no
                # export, whatever else the launch selects.
                group, flags = self._tested_settings(tp, policy="tiered")
                self.assertEqual(group, absent)
                self.assertEqual(flags, 0)
        opted_group, opted_flags = self._tested_settings(
            "1",
            {
                "SGLANG_TRITON_PDL": "0",
                "SGLANG_PENNY_W4_SAMPLER_DIR": "/opt/w4-sampler",
            },
        )
        self.assertEqual(opted_group["SGLANG_TRITON_PDL"], "0")
        self.assertEqual(opted_group["SGLANG_PENNY_W4_SAMPLER_DIR"], "/opt/w4-sampler")
        self.assertEqual(opted_group["SGLANG_PENNY_M16_BOTH"], "1")
        self.assertEqual(opted_flags, 2)
        blank, _ = self._tested_settings("1", {"SGLANG_TRITON_PDL": ""})
        self.assertEqual(blank["SGLANG_TRITON_PDL"], "1")
        # The report flags ride the two entry points' launch lines through the
        # one array the helper fills, so no route can carry one flag alone.
        for launcher in FRSPEC_LAUNCHERS:
            text = self.text(launcher)
            with self.subTest(launcher=str(launcher)):
                self.assertIn('"${PENNY_FRSPEC_TESTED_ARGS[@]}"', text)

    def test_the_two_rank_promotion_is_the_frspec_call_site_not_the_helper(self):
        # The plain NEXTN wrappers share this helper and share the levers, but they
        # keep their own 0.981 and were in no two-card report, so they must keep the
        # 3.2 topology policy: call the helper the way it has been called since 3.2
        # and TP2 gains nothing -- not the runner, not one lever. That call form is
        # also what an operator's mounted FR-Spec copy from before the promotion
        # makes, so updating an image cannot move a launch nobody measured; explicit
        # names still mean what they meant, and an unlisted one is still refused.
        for launcher in PLAIN_LAUNCHERS:
            text = self.text(launcher)
            with self.subTest(launcher=str(launcher)):
                self.assertIn('pennyroyal_select_wide_verify "$TP_SIZE"\n', text)
                self.assertNotIn('"$TP_SIZE" frspec', text)
        absent = {name: "__absent__" for name in self.WIDE_FLAGS}
        self.assertEqual(
            self._resolve_execution("2", {}, profile=""),
            {**absent, "runner": "flashinfer_cutlass"},
        )
        # TP1 needs no claim to get what it was qualified with, and since 3.2.1 that
        # includes the packed expert scales it is now qualified to default to.
        self.assertEqual(
            self._resolve_execution("1", {}, profile=""),
            {
                **{name: "1" for name in self.WIDE_FLAGS},
                "runner": "flashinfer_sm12x_nvfp4_penny",
            },
        )
        # An explicit name is the operator's own at either call site, and a
        # misspelling is refused at either.
        for profile in ("", "frspec"):
            with self.subTest(profile=profile):
                self.assertEqual(
                    self._resolve_execution(
                        "2", {"PENNY_MOE_RUNNER_BACKEND": "flashinfer_cutlass"}, profile
                    )["runner"],
                    "flashinfer_cutlass",
                )
                self.assertIn(
                    "flashinfer_trtllm",
                    self._refused_execution("2", "flashinfer_trtllm", profile),
                )

    def test_the_tp2_target_runner_is_a_narrowly_checked_override(self):
        # The two-rank launch measured on the 3.2.0-tp2-test image is the default
        # from 3.2.1, so TP2 runs prepared SM12x by default and accepts the CUTLASS
        # control. The TP1 recipe defaults to the packed name and accepts it under
        # either spelling, and the launcher reports that TP1 requirement whenever an
        # operator requests packing at a larger TP.
        sm12x = "flashinfer_sm12x_nvfp4"
        packed = "flashinfer_sm12x_nvfp4_penny"
        cutlass = "flashinfer_cutlass"
        cases = (
            ("1", {}, packed),
            ("1", {"PENNY_MOE_RUNNER_BACKEND": ""}, packed),
            ("1", {"PENNY_MOE_RUNNER_BACKEND": sm12x}, sm12x),
            ("1", {"PENNY_MOE_RUNNER_BACKEND": cutlass}, cutlass),
            ("1", {"PENNY_MOE_RUNNER_BACKEND": packed}, packed),
            ("2", {}, sm12x),
            ("2", {"PENNY_MOE_RUNNER_BACKEND": ""}, sm12x),
            ("2", {"PENNY_MOE_RUNNER_BACKEND": cutlass}, cutlass),
            ("2", {"PENNY_MOE_RUNNER_BACKEND": sm12x}, sm12x),
            ("3", {"PENNY_MOE_RUNNER_BACKEND": cutlass}, cutlass),
            ("3", {"PENNY_MOE_RUNNER_BACKEND": sm12x}, cutlass),
            ("8", {"PENNY_MOE_RUNNER_BACKEND": "triton"}, cutlass),
        )
        for tp, preset, runner in cases:
            with self.subTest(tp=tp, preset=preset):
                self.assertEqual(self._resolve_execution(tp, preset)["runner"], runner)
        for tp in ("2", "3"):
            with self.subTest(tp=tp):
                self.assertIn("TP_SIZE=1", self._refused_execution(tp, packed))
        for value in (
            "triton",
            "auto",
            "cutlass",
            "flashinfer_trtllm",
            "SM12X",
            "flashinfer_sm12x_nvfp4x",
            " flashinfer_cutlass",
        ):
            with self.subTest(value=value):
                refused = self._refused_execution("2", value)
                self.assertIn("flashinfer_cutlass", refused, value)
                self.assertIn(sm12x, refused, value)
                self.assertIn(
                    value, refused, "the refusal does not name what it refused"
                )

    def test_the_non_frspec_alternative_stays_explicit(self):
        for launcher in PLAIN_LAUNCHERS:
            text = self.text(launcher)
            with self.subTest(launcher=str(launcher)):
                self.assertNotIn("--speculative-token-map", text)


class ServedModelAliasTest(unittest.TestCase):
    """Issue #169 (@partizanna): the maintained NEXTN launchers serve an
    operator's alias from one optional env value, and every default stays the
    qualified name.

    These pin the mechanism at the file level: one --served-model-name per
    launch line, the qualified pennyroyal as the expansion's own default, the
    quoted one-argument handoff, and the Compose/run.sh plumbing. The legacy
    DFlash2 and 27B recipes are deliberately untouched and keep their pinned
    name. This test checks only the source and plumbing; the running behaviour
    (a launch that actually serves the alias and one that keeps the default) is
    verified independently against the prebuilt-image fixture in
    test/registered/unit/pennyroyal/test_prebuilt_container_launch.py.
    """

    LEGACY_LAUNCHERS = (
        CONFIGS / "serve-flash-next-dflash2.sh",
        CONFIGS / "serve-qwen38-27b-dflash2.sh",
        LAUNCH / "config" / "start-flash-next-dflash2.sh",
        LAUNCH / "config" / "start-27b-dflash2.sh",
    )

    def test_every_maintained_launcher_expands_the_alias_exactly_once(self):
        for launcher in NEXT_LAUNCHERS:
            with self.subTest(launcher=str(launcher)):
                text = launcher.read_text()
                self.assertEqual(text.count("--served-model-name"), 1, launcher)
                self.assertIn(
                    '--served-model-name "${SERVED_MODEL_NAME:-pennyroyal}"',
                    text,
                    launcher,
                )

    def test_the_legacy_recipes_keep_their_pinned_name(self):
        # Out of scope for #169: no alias, and the shared expansion must not
        # quietly make a retired recipe read a value nothing qualified there.
        for launcher in self.LEGACY_LAUNCHERS:
            with self.subTest(launcher=str(launcher)):
                text = launcher.read_text()
                self.assertIn("--served-model-name pennyroyal", text)
                self.assertNotIn("SERVED_MODEL_NAME", text)

    def test_the_container_routes_carry_the_alias_to_the_startup(self):
        # Compose has no startup file to carry the setting, so it forwards the
        # variable like the other runtime knobs...
        compose = (ROOT / "docker" / "pennyroyal" / "compose.yaml").read_text()
        self.assertIn("SERVED_MODEL_NAME: ${SERVED_MODEL_NAME:-}", compose)
        # ...and the image entrypoint normalizes Compose's blank so it must
        # behave exactly like an unset value: the qualified default.
        entrypoint = (ROOT / "docker" / "pennyroyal" / "entrypoint.sh").read_text()
        self.assertRegex(entrypoint, r"for optional in [^;]*SERVED_MODEL_NAME")
        # The shipped run.sh forwards a caller-exported alias as one quoted -e
        # pair (no eval, no splitting), and only when nonempty, so the default
        # launch is unchanged; the generated run.sh copies this template.
        run_sh = (LAUNCH / "run.sh").read_text()
        self.assertIn(
            'if [[ -n "${SERVED_MODEL_NAME:-}" ]]; then\n'
            '  docker_args+=(-e "SERVED_MODEL_NAME=$SERVED_MODEL_NAME")',
            run_sh,
        )


class ContainerDefaultsTest(unittest.TestCase):
    def test_the_default_image_targets_the_current_release(self):
        self.assertEqual(pc.DEFAULT_IMAGE, RELEASED_IMAGE)
        # Every public container entry point agrees on the release: the
        # manual launcher and the manual Compose pair (a v2.5.3 image under
        # the new startup files would lack the approved adaptive default).
        for path in (
            LAUNCH / "run.sh",
            ROOT / "docker" / "pennyroyal" / "compose.yaml",
            ROOT / "docker" / "pennyroyal" / ".env.example",
        ):
            with self.subTest(path=str(path)):
                text = self.text(path)
                # One literal on purpose: the entry points must not drift apart.
                self.assertIn(RELEASED_IMAGE, text)
                self.assertNotIn("v2.5.3", text)

    def test_the_release_asset_names_the_same_release(self):
        # The startup banner reads the version asset and the launch files read
        # the image default: one release line, or a v3.0.x image boots under a
        # banner naming something else.
        version = (ROOT / "configs" / "pennyroyal" / "pennyroyal.version").read_text()
        self.assertEqual(version.strip(), RELEASED_IMAGE.rsplit(":v", 1)[1])

    def test_generated_run_sh_carries_the_default_image(self):
        source = self.text(ROOT / "scripts" / "pennyroyal" / "penny_config.py")
        self.assertRegex(
            source,
            r'plan\.env\.get\("PENNYROYAL_IMAGE", DEFAULT_IMAGE\)',
        )

    def text(self, path: Path) -> str:
        self.assertTrue(path.is_file(), f"container file missing: {path}")
        return path.read_text()


class SharedImageCacheLaunchPathTest(unittest.TestCase):
    """One optional pair of settings, eight public launch paths, one helper.

    The runtime takes the directory only with a positive budget, and keeps the
    existing per-worker cache when the budget arrives alone, so the launch files
    have to agree about that rule instead of each route inventing its own. These
    checks pin the shared helper as the single place the pair becomes argv; the
    real launches are
    test/registered/unit/pennyroyal/test_prebuilt_container_launch.py.
    """

    LAUNCHERS = (
        CONFIGS / "serve-flash-next.sh",
        CONFIGS / "serve-flash-next-frspec.sh",
        CONFIGS / "serve-flash-next-dflash2.sh",
        CONFIGS / "serve-qwen38-27b-dflash2.sh",
        LAUNCH / "config" / "start-flash-next.sh",
        LAUNCH / "config" / "start-flash-next-frspec.sh",
        LAUNCH / "config" / "start-flash-next-dflash2.sh",
        LAUNCH / "config" / "start-27b-dflash2.sh",
    )

    def test_every_launch_path_builds_the_same_argument_array(self):
        for launcher in self.LAUNCHERS:
            with self.subTest(launcher=str(launcher)):
                text = launcher.read_text()
                # The helper is read, resolved and spliced; no launch path states the
                # flags of its own, so none can drift from the others. A recipe is
                # always read from the tree it ships with; a mounted startup file is
                # read from the image the operator chose, which may predate the
                # helper, so that one copy has to carry the empty array on its own
                # and refuse a cache it cannot build rather than ignore the setting.
                if launcher.parent == LAUNCH / "config":
                    self.assertRegex(
                        text,
                        r"PENNY_MM_PREPROCESS_CACHE_ARGS=\(\)\n"
                        r'if \[\[ -n "\$\{PENNY_MM_PREPROCESS_CACHE_DIR:-\}'
                        r'\$\{PENNY_MM_PREPROCESS_CACHE_SIZE_MB:-\}" \]\]; then\n'
                        r'  if \[\[ ! -r "\$IMAGE_CONFIGS/mm-preprocess-cache\.sh" '
                        r"\]\]; then",
                    )
                    self.assertIn("which this image does not carry", text)
                else:
                    self.assertRegex(
                        text,
                        r'source ".*\$SCRIPT_DIR/mm-preprocess-cache\.sh"\n'
                        r"pennyroyal_mm_preprocess_cache_args\n",
                    )
                self.assertIn('"${PENNY_MM_PREPROCESS_CACHE_ARGS[@]}"', text)

    def test_the_startup_files_state_the_pair_they_read(self):
        # Off by default, on the line an operator edits and the configurator
        # writes, in the file the container launch actually reads.
        for launcher in self.LAUNCHERS:
            if launcher.parent != LAUNCH / "config":
                continue
            with self.subTest(launcher=str(launcher)):
                text = launcher.read_text()
                self.assertIn("PENNY_MM_PREPROCESS_CACHE_DIR=\n", text)
                self.assertIn("PENNY_MM_PREPROCESS_CACHE_SIZE_MB=\n", text)

    def test_the_shared_helper_is_the_only_place_the_pair_becomes_flags(self):
        helper = (CONFIGS / "mm-preprocess-cache.sh").read_text()
        self.assertIn('--mm-preprocess-cache-dir "$directory"', helper)
        self.assertIn('--mm-preprocess-cache-size-mb "$budget"', helper)
        # A directory without a positive budget stops the launch, and the reason
        # names both settings; a lone budget, 0 included, is still forwarded.
        self.assertIn("needs a positive PENNY_MM_PREPROCESS_CACHE_SIZE_MB", helper)
        self.assertIn("must be a whole number of MiB", helper)
        self.assertIn("must be an absolute directory", helper)
        for launcher in self.LAUNCHERS:
            text = launcher.read_text()
            self.assertNotIn("--mm-preprocess-cache", text, launcher)


class QualifiedTP1PLEIsolationTest(unittest.TestCase):
    """One NVMe-only case the launched-route checks cannot reach.

    The route checks in
    test/registered/unit/pennyroyal/test_prebuilt_container_launch.py pin the
    qualified defaults, the blank and spelled-out opt-outs and the packed-only
    cache on the RAM backend, which is the only backend a stand-in image can
    boot. The NVMe overlay owns its own PLE bytes and its own reader, so this
    pins the one thing those routes cannot show: the qualified launch names no
    early read when the resolved backend is nvme -- and an explicit value still
    ships there, because the launcher defaults and never decides.
    """

    def _resolved_on_nvme(self, preset: dict[str, str] = {}) -> dict[str, str]:
        import subprocess

        names = (
            "SGLANG_MOE_BULK_LOAD",
            "SGLANG_MOE_BULK_PAGE_CACHE",
            "SGLANG_PLE_EARLY_READ",
            "SGLANG_SM12X_PACKED_SCALE_CACHE",
        )
        helper = CONFIGS / "qfn-execution.sh"
        self.assertTrue(helper.is_file(), f"execution helper missing: {helper}")
        prelude = "; ".join(
            [f"unset {name}" for name in names]
            + [f"export {name}={shlex.quote(value)}" for name, value in preset.items()]
        )
        # set -e and the runner first, exactly as both FR-Spec entry points do.
        script = (
            f"set -euo pipefail; {prelude}; export CACHE_BASE=/cache; "
            f'source "{helper}"; '
            "pennyroyal_frspec_moe_runner 1 frspec; "
            "pennyroyal_frspec_qualified_load 1 nvme; "
            "for name in " + " ".join(names) + '; do printf "%s=%s " "$name" '
            '"${!name-__absent__}"; done; echo'
        )
        run = subprocess.run(
            ["bash", "-c", script, "bash"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        return dict(pair.split("=", 1) for pair in run.stdout.split())

    def test_the_nvme_backend_keeps_its_own_ple_read(self):
        resolved = self._resolved_on_nvme()
        self.assertEqual(resolved["SGLANG_PLE_EARLY_READ"], "__absent__")
        # The rest of the fast front does not touch PLE and still ships.
        self.assertEqual(resolved["SGLANG_MOE_BULK_LOAD"], "1")
        self.assertEqual(resolved["SGLANG_MOE_BULK_PAGE_CACHE"], "1")
        self.assertEqual(
            resolved["SGLANG_SM12X_PACKED_SCALE_CACHE"], "/cache/sglang/packed_scales"
        )
        # A value exported anyway passes through, like every value here: the
        # runtime's own --ple-offload-embedding gate, not the launcher, decides
        # that an NVMe launch has no host-RAM table to fill.
        chosen = self._resolved_on_nvme({"SGLANG_PLE_EARLY_READ": "1"})
        self.assertEqual(chosen["SGLANG_PLE_EARLY_READ"], "1")


class DFlash2RoutedWidthRecipeTest(unittest.TestCase):
    """The Flash-Next DFlash2 launch paths carry the qualified routed profile:
    the FR-Spec map, the fixed width policy, the widest routed launch width, and
    the graph settings that routing needs. Static text on purpose — the argv-
    level checks live in test_flash_next_dflash2_profile.py, which really runs
    the launch blocks."""

    DFLASH2_LAUNCHERS = (
        CONFIGS / "serve-flash-next-dflash2.sh",
        LAUNCH / "config" / "start-flash-next-dflash2.sh",
    )

    def text(self, path: Path) -> str:
        self.assertTrue(path.is_file(), f"launch recipe missing: {path}")
        return path.read_text()

    def test_the_shipped_routing_policy_is_the_approved_file(self):
        policy = CONFIGS / "adaptive-dflash2.json"
        self.assertEqual(
            hashlib.sha256(policy.read_bytes()).hexdigest(), ADAPTIVE_DFLASH2_SHA256
        )
        import json

        tiers = json.loads(policy.read_text())
        self.assertEqual(tiers["1"]["candidate_steps"], [5])
        self.assertEqual(tiers["2"]["candidate_steps"], [3])

    def test_every_dflash2_launcher_routes_widths_and_carries_the_map(self):
        for launcher in self.DFLASH2_LAUNCHERS:
            text = self.text(launcher)
            with self.subTest(launcher=str(launcher)):
                # Launch at the widest routed width (block 6 at topk 1) so no
                # routed width exceeds the captured allocations.
                self.assertIn("SPEC_STEPS=5", text)
                self.assertIn("DRAFT_TOKENS=6", text)
                self.assertIn("--speculative-num-steps", text)
                self.assertIn("--speculative-adaptive", text)
                self.assertIn("adaptive-dflash2.json", text)
                self.assertIn("--speculative-token-map", text)
                self.assertIn("frspec/flash-next-64k.pt", text)
                # Prefill graphs are off; the decode bucket list is left to the
                # runtime, which captures the single-request bucket alongside the
                # rest of the reachable batches. Forcing a one-bucket list here
                # would take the graphs away from the C2+ widths.
                self.assertIn("--disable-prefill-cuda-graph", text)
                self.assertNotIn("--cuda-graph-bs", text)
                # The routed width is not an operator knob any more.
                self.assertNotIn("SPECULATIVE_NUM_DRAFT_TOKENS", text)

    def test_every_dflash2_launcher_names_routing_in_the_namespace(self):
        for launcher in self.DFLASH2_LAUNCHERS:
            text = self.text(launcher)
            with self.subTest(launcher=str(launcher)):
                # Identity follows the computation: the map and the policy are
                # hashed in, so neither can be swapped while reusing the cache.
                self.assertIn('--field "speculative_adaptive=true"', text)
                self.assertIn(
                    '--field "speculative_adaptive_policy_sha256=$ADAPTIVE', text
                )
                self.assertRegex(text, r'--field "draft_token_map_sha256=\$TOKEN_MAP')
                self.assertIn('--field "speculative_num_steps=$SPEC_STEPS"', text)
                self.assertIn('--field "prefill_cuda_graph=disabled"', text)
                # No checksum gate: the hash is identity, not a boot refusal.
                self.assertNotIn(f"== {ADAPTIVE_DFLASH2_SHA256}", text)
                self.assertNotIn(f"== {TOKEN_MAP_SHA256}", text)

    def test_the_routed_recipes_keep_the_runtime_graph_bucket_list(self):
        # Focused regression check: neither public DFlash2 path may narrow decode
        # graph capture. A --cuda-graph-bs-decode list here would reduce the
        # captured buckets to the ones named, and the W4 tier at C2+ would boot
        # with its graphs disabled by the runtime.
        for launcher in self.DFLASH2_LAUNCHERS:
            with self.subTest(launcher=str(launcher)):
                self.assertNotIn("--cuda-graph-bs-decode", self.text(launcher))
                self.assertNotIn('--field "decode_graph_bs', self.text(launcher))

    def test_the_maintained_mtp_recipes_are_untouched_by_this_profile(self):
        # Maintained is not rewritten: the native-MTP launchers keep their own
        # static NEXTN widths, policy and memory fraction, and none of them
        # picks up the routed DFlash2 policy file.
        for launcher in NEXT_LAUNCHERS:
            text = self.text(launcher)
            with self.subTest(launcher=str(launcher)):
                self.assertIn("--speculative-algorithm NEXTN", text)
                self.assertIn('--speculative-num-steps "$PENNY_MTP_SPEC_STEPS"', text)
                self.assertRegex(
                    text, r'source ".*(SCRIPT_DIR|IMAGE_CONFIGS)/mtp-policy\.sh"'
                )
                self.assertIn('"$ADAPTIVE_CONFIG"', text)
                self.assertNotIn("adaptive-dflash2.json", text)
                # The retained native fractions: 0.981 on the plain recipe, and the
                # measured 0.97 the retained-MTP configuration update left on FR-Spec
                # for every topology but the two-rank launch, where the field report
                # moved it (both selections are the shared helper's, above).
                if launcher in FRSPEC_LAUNCHERS:
                    # Both FR-Spec copies take the topology selection, and neither
                    # may re-hardcode a fraction of its own.
                    self.assertIn(
                        '--mem-fraction-static "$PENNY_MEM_FRACTION_STATIC" \\', text
                    )
                    self.assertNotIn("--mem-fraction-static 0.", text)
                else:
                    self.assertIn("--mem-fraction-static 0.981 \\", text)
                self.assertNotIn("--cuda-graph-bs", text)
        for launcher in self.DFLASH2_LAUNCHERS:
            self.assertIn("--mem-fraction-static 0.95", self.text(launcher))
            # The DFlash2 recipes route their own width and never read the
            # native selector, so its launch line and policy file are unchanged.
            self.assertNotIn("mtp-policy.sh", self.text(launcher))
            self.assertIn('--speculative-num-steps "$SPEC_STEPS"', self.text(launcher))


class QualifiedRustServingPathTest(unittest.TestCase):
    """The required serving path reaches the process that serves the model.

    The five values are the shared helper's, exported when it is read, so these
    checks run the four real launch files against the same kind of stand-in
    virtualenv the container checks use: a `python` and `sglang` that record the
    environment they were exec'd with. What is pinned is what the server receives,
    under ambient values that would otherwise fall back, on both recipes and on
    both the native and the mounted path. CPU only, and the disk tier is off
    because the namespace derivation is the one step a launch route may skip.
    """

    NAMES = (
        "SGLANG_RUST_SERVER",
        "SGLANG_RUST_BUILD_MODE",
        "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND",
        "SGLANG_PENNY_RUST_TOKEN_REUSE",
        "SGLANG_EXPERIMENTAL_CPP_RADIX_TREE",
    )
    QUALIFIED = {
        "SGLANG_RUST_SERVER": "1",
        "SGLANG_RUST_BUILD_MODE": "never",
        "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND": "rust",
        "SGLANG_PENNY_RUST_TOKEN_REUSE": "1",
        "SGLANG_EXPERIMENTAL_CPP_RADIX_TREE": "0",
    }
    # A value for every name that would take the old HTTP server, the Python tree
    # or the C++ tree, if any of them were still read from the environment.
    FALLBACK = {
        "SGLANG_RUST_SERVER": "0",
        "SGLANG_RUST_BUILD_MODE": "auto",
        "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND": "python",
        "SGLANG_PENNY_RUST_TOKEN_REUSE": "0",
        "SGLANG_EXPERIMENTAL_CPP_RADIX_TREE": "1",
    }
    RETIRED_RECIPES = (
        CONFIGS / "serve-flash-next-dflash2.sh",
        CONFIGS / "serve-qwen38-27b-dflash2.sh",
        LAUNCH / "config" / "start-flash-next-dflash2.sh",
        LAUNCH / "config" / "start-27b-dflash2.sh",
    )
    # The qualified FR-Spec tokenizer, which a synthetic checkpoint cannot be.
    TOKENIZER_SHA256 = (
        "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"
    )

    def _launch(
        self, launcher: Path, tp: str, preset: dict[str, str] = {}
    ) -> tuple[object, dict[str, str], list[str]]:
        """Run one launch file, and report its exit with the served env and argv.

        The environment is built rather than inherited, so nothing a developer's
        shell happens to export can decide what a check sees.
        """
        import os
        import shutil
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory() as raw:
            temp = Path(raw)
            bin_dir = temp / "bin"
            bin_dir.mkdir()
            capture = temp / "capture"
            # The two -c probes a launch runs are answered (the visible device
            # count, and the Torch version plus effective online-FP8 precision) so
            # no route is short-circuited; every other call is the server, and it
            # records the five names -- telling an unset one from an empty one --
            # and the argv it was handed.
            recorder = (
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                'if [[ "${1:-}" == -c ]]; then\n'
                '  case "$2" in\n'
                "    *device_count*) printf '2\\n' ;;\n"
                '    *) printf "2.9.0\\nfalse\\n" ;;\n'
                "  esac\n"
                "  exit 0\n"
                "fi\n"
                "for name in " + " ".join(self.NAMES) + "; do\n"
                '  printf "%s=%s\\n" "$name" "${!name-__absent__}"\n'
                "done >> " + shlex.quote(str(capture)) + "\n"
                'printf "argv=%s\\n" "$@" >> ' + shlex.quote(str(capture)) + "\n"
            )
            for tool in ("python", "sglang"):
                (bin_dir / tool).write_text(recorder)
                (bin_dir / tool).chmod(0o755)
            (bin_dir / "sha256sum").write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                'for argument in "$@"; do\n'
                '  case "$argument" in\n'
                "    */tokenizer.json)\n"
                f"      printf '{self.TOKENIZER_SHA256}  %s\\n' \"$argument\"\n"
                "      exit 0 ;;\n"
                "  esac\n"
                "done\n"
                f'exec "{shutil.which("sha256sum")}" "$@"\n'
            )
            (bin_dir / "sha256sum").chmod(0o755)
            model = temp / "checkpoint"
            model.mkdir()
            for name in ("config.json", "tokenizer.json"):
                (model / name).write_text("{}")
            (model / "model.safetensors.index.json").write_text('{"weight_map":{}}')
            cache = temp / "cache"
            cache.mkdir()
            (temp / "home").mkdir()
            script = launcher
            if launcher.parent == LAUNCH / "config":
                # A mounted startup file states its own checkpoint, topology and
                # disk tier: those are the settings an operator edits, so they are
                # what a check edits too.
                text = launcher.read_text()
                text = text.replace("TP_SIZE=1\n", f"TP_SIZE={tp}\n")
                text = text.replace(
                    'TARGET_MODEL="/models/RadixArk-Qwen3.8-Flash-Next-NVFP4"',
                    f'TARGET_MODEL="{model}"',
                )
                script = temp / launcher.name
                script.write_text(text.replace("NIXL=on\n", "NIXL=off\n"))
            run = subprocess.run(
                ["bash", str(script)],
                env={
                    "PATH": os.pathsep.join((str(bin_dir), "/usr/bin", "/bin")),
                    "HOME": str(temp / "home"),
                    # The mounted startup files reach the image through REPO_ROOT,
                    # so the tree these checks run from is the stand-in image.
                    "REPO_ROOT": str(ROOT),
                    "PYTHON": str(bin_dir / "python"),
                    "SGLANG_EXE": str(bin_dir / "sglang"),
                    "TARGET_MODEL": str(model),
                    "CACHE_BASE": str(cache),
                    "NIXL": "off",
                    "CUDA_VISIBLE_DEVICES": "0,1",
                    "TP_SIZE": tp,
                    **preset,
                },
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
            recorded = capture.read_text().splitlines() if capture.exists() else []
        served: dict[str, str] = {}
        argv: list[str] = []
        for line in recorded:
            if line.startswith("argv="):
                argv.append(line[len("argv=") :])
            else:
                name, _, value = line.partition("=")
                if name in self.NAMES:
                    served[name] = value
        return run, served, argv

    @staticmethod
    def _flag(argv: list[str], flag: str) -> str:
        return argv[argv.index(flag) + 1]

    def test_the_five_names_belong_to_the_shared_helper_and_nobody_else(self):
        helper = (CONFIGS / "qfn-execution.sh").read_text()
        for name, value in self.QUALIFIED.items():
            # Assigned once, and never defaulted: a name the environment can still
            # be read for is the fallback these launches do not offer.
            self.assertEqual(helper.count(f"export {name}={value}\n"), 1, name)
            self.assertNotIn(f"{name}:-", helper, name)
        for launcher in (*NEXT_LAUNCHERS, *self.RETIRED_RECIPES):
            text = launcher.read_text()
            with self.subTest(launcher=str(launcher)):
                for name in self.NAMES:
                    # No launch path repeats the decision, so none can drift from
                    # it, soften it, or carry it into a deprecated recipe.
                    self.assertNotIn(name, text)

    def test_every_maintained_launch_route_takes_the_five_values(self):
        for launcher in NEXT_LAUNCHERS:
            for tp in ("1", "2"):
                with self.subTest(launcher=str(launcher), tp=tp):
                    run, served, argv = self._launch(launcher, tp)
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertEqual(served, self.QUALIFIED, launcher)
                    # The TP selections this decision may not move, read off the
                    # same argv the server was handed.
                    self.assertEqual(self._flag(argv, "--tp"), tp)
                    fraction = self._flag(argv, "--mem-fraction-static")
                    if launcher in FRSPEC_LAUNCHERS:
                        self.assertEqual(fraction, {"1": "0.9733", "2": "0.94"}[tp])
                        self.assertEqual(
                            self._flag(argv, "--moe-runner-backend"),
                            (
                                "flashinfer_sm12x_nvfp4"
                                if tp == "2"
                                else "flashinfer_sm12x_nvfp4_penny"
                            ),
                        )
                    else:
                        self.assertEqual(fraction, "0.981")
                        self.assertNotIn("--moe-runner-backend", argv)

    def test_an_ambient_fallback_choice_does_not_survive_the_launch(self):
        # A saved container environment or a stale -e pair naming the old HTTP
        # server or the Python tree: the requirement wins on every route, at either
        # topology, because nothing here is defaulted.
        for launcher in NEXT_LAUNCHERS:
            for tp in ("1", "2"):
                with self.subTest(launcher=str(launcher), tp=tp):
                    run, served, _ = self._launch(launcher, tp, self.FALLBACK)
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertEqual(served, self.QUALIFIED)


if __name__ == "__main__":
    unittest.main()
