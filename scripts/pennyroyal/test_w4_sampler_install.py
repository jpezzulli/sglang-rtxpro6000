"""CPU-only checks for the W4 verify pair packaging (no nvcc, no GPU, no import).

install.py compiles the two tested sources under
python/sglang/srt/speculative/csrc into the package-local pair that
penny_w4_sampler.py dlopens, and docker/pennyroyal/Dockerfile runs it and its
--check at image build time. These checks stand in nvcc and nm -- no CUDA
toolkit, no driver, no model -- and pin what must not move: the screened flag
list and its one per-source addition (--use_fast_math reaching compact_air.cu
and only it), CUDACXX/CUDA_HOME/PATH resolution with CUDAHOSTCXX reaching
-ccbin, the accepted FlashInfer pin, the pair installed beside its sources,
both staged builds export-checked through `nm -D` before either install
touches the pair, missing members named instead of skipped, and the environment
gate: disabled when unset, the literal `package` resolved to this checkout's
csrc, a dev directory passed through.
"""

import contextlib
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
CSRC = REPO_ROOT / "python" / "sglang" / "srt" / "speculative" / "csrc"
FLASHINFER_VERSION = json.loads(
    (HERE / "flashinfer" / "accepted-sources.json").read_text()
)["flashinfer_python"]

SPEC = importlib.util.spec_from_file_location(
    "penny_w4_sampler_install", HERE / "w4_sampler" / "install.py"
)
STEP = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(STEP)

# The sampler half binds ctypes signatures at import and reaches torch and
# sglang.srt only inside methods, so these stubs keep the gate check off the
# inference runtime and off any GPU.
SAMPLER_SPEC = importlib.util.spec_from_file_location(
    "penny_w4_sampler",
    CSRC.parent / "penny_w4_sampler.py",
)
SAMPLER = importlib.util.module_from_spec(SAMPLER_SPEC)


def stub_modules():
    """The stand-ins the sampler imports resolve to while a check runs."""
    torch = types.ModuleType("torch")
    torch.device = lambda kind, index=None: types.SimpleNamespace(
        type=str(kind), index=index
    )
    torch.cuda = types.SimpleNamespace(current_device=lambda: 0)
    utils = types.ModuleType("sglang.srt.utils")
    async_probe = types.ModuleType("sglang.srt.utils.async_probe")
    async_probe.maybe_detect_nan = lambda *_args, **_kwargs: None
    utils.async_probe = async_probe
    sglang = types.ModuleType("sglang")
    sglang.srt = types.ModuleType("sglang.srt")
    sglang.srt.utils = utils
    distributed = types.ModuleType("sglang.srt.distributed")
    distributed.get_tp_group = lambda: types.SimpleNamespace(world_size=1)
    sglang.srt.distributed = distributed
    return {
        "torch": torch,
        "sglang": sglang,
        "sglang.srt": sglang.srt,
        "sglang.srt.utils": utils,
        "sglang.srt.utils.async_probe": async_probe,
        "sglang.srt.distributed": distributed,
    }


@contextlib.contextmanager
def stubbed_environment():
    saved = {name: sys.modules.get(name) for name in stub_modules()}
    saved_environ = dict(os.environ)
    sys.modules.update(stub_modules())
    try:
        yield
    finally:
        for name, module in saved.items():
            if module is None:
                del sys.modules[name]
            else:
                sys.modules[name] = module
        os.environ.clear()
        os.environ.update(saved_environ)


NVCC_STUB = """#!/bin/sh
printf '%s\\n' "$@" >> "$FAKE_TOOL_LOG"
if [ -n "$FAKE_NVCC_FAIL" ]; then
    for arg in "$@"; do
        [ "$arg" = "$FAKE_NVCC_FAIL" ] && exit 1
    done
fi
out=""
prev=""
for arg in "$@"; do
    if [ "$prev" = "-o" ]; then out="$arg"; fi
    prev="$arg"
done
echo built > "$out"
"""

NM_STUB = """#!/bin/sh
printf '%s\\n' "$@" >> "$FAKE_TOOL_LOG"
for arg in "$@"; do
    if [ "$arg" = "-D" ]; then
        cat "$FAKE_NM_OUT"
        exit 0
    fi
done
exit 2
"""

# The sampler loads once, against the stubs, before any test touches it.
with stubbed_environment():
    assert SAMPLER_SPEC.loader is not None
    SAMPLER_SPEC.loader.exec_module(SAMPLER)
STEP_ENV = SAMPLER.ENV_DIR

ALL_EXPORTS = (
    "0000000000001000 T pr_air\n"
    "0000000000001100 T pr_air_blocks\n"
    "0000000000001200 T pr_air_w4\n"
    "0000000000001300 T pr_chain\n"
)


class PackagingTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="penny-w4-check-")
        self.root = Path(self.temp.name)
        self.log = self.root / "tool-args"
        self.bin = self.root / "bin"
        self.bin.mkdir()
        for name, script in (("nvcc", NVCC_STUB), ("nm", NM_STUB)):
            stub = self.bin / name
            stub.write_text(script)
            stub.chmod(0o755)
        # A checkout to install into: the pair's sources, nothing else.
        self.csrc = self.root / "python" / "sglang" / "srt" / "speculative" / "csrc"
        self.csrc.mkdir(parents=True)
        for source in ("compact_air.cu", "compact_chain.cu"):
            (self.csrc / source).write_text("// screened\n")
        # The FlashInfer of the build interpreter: accepted pin, headers present.
        self.site = self.root / "site"
        (self.site / "flashinfer" / "data" / "include" / "flashinfer").mkdir(
            parents=True
        )
        self.accepted_pin()
        self.table = self.root / "symbols"
        self.table.write_text(ALL_EXPORTS)

    def tearDown(self):
        self.temp.cleanup()

    def accepted_pin(self, version=FLASHINFER_VERSION):
        info = self.site / f"flashinfer_python-{version}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Name: flashinfer-python\nVersion: {version}\n")
        return self.site / "flashinfer"

    def environment(self, **overrides):
        # The stubs run external commands, so the search keeps /bin.
        environ = {
            "PATH": os.pathsep.join((str(self.bin), "/bin")),
            "FAKE_TOOL_LOG": str(self.log),
            "FAKE_NM_OUT": str(self.table),
        }
        environ.update(overrides)
        return environ

    def recorded(self):
        return self.log.read_text().splitlines() if self.log.is_file() else []

    def nvcc_commands(self):
        """The recorded argument lines of each stand-in nvcc invocation.

        "$@" never names the program, so invocations split on -O3, the first
        flag of BUILD_FLAGS; the export-check lines land in the block that
        precedes them.
        """
        commands, current = [], None
        for line in self.recorded():
            if line == "-O3":
                current = [line]
                commands.append(current)
            elif current is not None:
                current.append(line)
        return [command for command in commands if "-arch=sm_120a" in command]

    def build(self, **environ_overrides):
        with stubbed_environment():
            return STEP.build(
                package_root=self.root / "python",
                flashinfer_package=self.site / "flashinfer",
                environ=self.environment(**environ_overrides),
            )

    def test_recipe_is_the_screened_flag_list(self):
        common = dict(
            compiler="nvcc",
            include=Path("/opt/env/site-packages/flashinfer/data/include"),
            host_compiler="/usr/bin/g++-15",
            destination=Path("/tmp/scratch/compact_air.so"),
        )
        air = STEP.nvcc_argv(
            source=Path("/checkout/csrc/compact_air.cu"),
            extra_flags=STEP.PAIR["compact_air"][2],
            **common,
        )
        self.assertEqual(
            air,
            [
                "nvcc",
                "-O3",
                "-arch=sm_120a",
                "--expt-relaxed-constexpr",
                "--extended-lambda",
                "-shared",
                "-Xcompiler",
                "-fPIC",
                "--use_fast_math",
                "-ccbin",
                "/usr/bin/g++-15",
                "-I",
                "/opt/env/site-packages/flashinfer/data/include",
                "-o",
                "/tmp/scratch/compact_air.so",
                "/checkout/csrc/compact_air.cu",
            ],
        )
        chain = STEP.nvcc_argv(
            source=Path("/checkout/csrc/compact_chain.cu"),
            extra_flags=STEP.PAIR["compact_chain"][2],
            **common,
        )
        self.assertNotIn("--use_fast_math", chain)
        self.assertNotIn(
            "-ccbin",
            STEP.nvcc_argv(
                source=Path("/s"),
                destination=Path("/o"),
                include=Path("/i"),
                compiler="nvcc",
                host_compiler="",
            ),
        )

    def test_fast_math_reaches_the_air_build_alone(self):
        self.build()
        by_source = {
            next(line for line in command if line.endswith(".cu")): command
            for command in self.nvcc_commands()
        }
        self.assertEqual(len(by_source), 2)
        for source, command in by_source.items():
            self.assertEqual(
                "--use_fast_math" in command, source.endswith("compact_air.cu")
            )

    def test_compiler_is_the_one_the_environment_names(self):
        named = self.bin / "nvcc"
        self.assertEqual(STEP.resolve_nvcc({"CUDACXX": str(named)}), str(named))
        home = self.root / "cuda"
        (home / "bin").mkdir(parents=True)
        (home / "bin" / "nvcc").write_text("#!/bin/sh\n")
        self.assertEqual(
            STEP.resolve_nvcc({"CUDA_HOME": str(home)}), str(home / "bin" / "nvcc")
        )
        self.assertEqual(STEP.resolve_nvcc({"PATH": str(self.bin)}), str(named))
        with self.assertRaises(RuntimeError) as raised:
            STEP.resolve_nvcc({"PATH": str(self.root / "nowhere")})
        self.assertIn("CUDACXX", str(raised.exception))

    def test_build_installs_the_pair_beside_its_sources(self):
        report = self.build(CUDAHOSTCXX=str(self.bin / "g++-stub"))
        for module in ("compact_air", "compact_chain"):
            library = self.csrc / f"{module}.so"
            self.assertEqual(report["installed"][module], str(library))
            self.assertTrue(library.is_file() and library.stat().st_size > 0)
        recorded = self.recorded()
        self.assertIn("-arch=sm_120a", recorded)
        self.assertIn("--extended-lambda", recorded)
        self.assertIn("-ccbin", recorded)
        self.assertIn(str(self.site / "flashinfer" / "data" / "include"), recorded)
        # Both staged objects went through the dynamic-export gate.
        self.assertIn("-D", recorded)
        self.assertEqual(recorded.count("--extern-only"), 2)

    def test_a_failing_second_build_leaves_the_installed_pair_alone(self):
        for module in ("compact_air", "compact_chain"):
            (self.csrc / f"{module}.so").write_text(f"prior {module}\n")
        with self.assertRaises(RuntimeError) as raised:
            self.build(FAKE_NVCC_FAIL=str(self.csrc / "compact_chain.cu"))
        self.assertIn("compact_chain.cu", str(raised.exception))
        for module in ("compact_air", "compact_chain"):
            self.assertEqual(
                (self.csrc / f"{module}.so").read_text(), f"prior {module}\n"
            )

    def test_a_missing_member_of_the_pair_stops_the_build(self):
        (self.csrc / "compact_chain.cu").unlink()
        with self.assertRaises(RuntimeError) as raised:
            self.build()
        self.assertIn("compact_chain.cu", str(raised.exception))
        self.assertFalse((self.csrc / "compact_air.so").exists())

    def test_a_foreign_flashinfer_is_named_and_refused(self):
        import shutil as _shutil

        _shutil.rmtree(self.site / f"flashinfer_python-{FLASHINFER_VERSION}.dist-info")
        self.accepted_pin("0.6.17")
        with self.assertRaises(RuntimeError) as raised:
            self.build()
        self.assertIn("0.6.17", str(raised.exception))
        self.assertIn(FLASHINFER_VERSION, str(raised.exception))

    def check(self, nm_out=None, **environ_overrides):
        if nm_out is not None:
            self.table.write_text(nm_out)
        with stubbed_environment():
            return STEP.check(
                package_root=self.root / "python",
                nm=str(self.bin / "nm"),
                environ=self.environment(**environ_overrides),
            )

    def test_check_requires_the_bound_exports(self):
        for module in ("compact_air", "compact_chain"):
            (self.csrc / f"{module}.so").write_text("built\n")
        report = self.check()
        self.assertEqual(
            report["compact_air"]["exports"], ["pr_air_w4", "pr_air_blocks"]
        )
        self.assertEqual(report["compact_chain"]["exports"], ["pr_chain"])
        (self.csrc / "compact_chain.so").unlink()
        with self.assertRaises(RuntimeError) as raised:
            self.check()
        self.assertIn("compact_chain.so", str(raised.exception))
        (self.csrc / "compact_chain.so").write_text("stale\n")
        with self.assertRaises(RuntimeError) as raised:
            self.check(nm_out=ALL_EXPORTS.replace("0 T pr_chain\n", "0 T pr_other\n"))
        self.assertIn("pr_chain", str(raised.exception))

    def test_check_rejects_versioned_and_data_exports(self):
        # A real ELF exporting only pr_chain@VERSION_1 passes a name-only
        # read yet fails ctypes' unversioned lookup; a data symbol binds as
        # the wrong kind. A default GNU version is the one dlopen resolves.
        for module in ("compact_air", "compact_chain"):
            (self.csrc / f"{module}.so").write_text("built\n")
        for line in (
            "0" * 16 + " T pr_chain@VERSION_1",
            "0" * 16 + " D pr_chain",
        ):
            table = ALL_EXPORTS.replace("0000000000001300 T pr_chain\n", line + "\n")
            with self.assertRaises(RuntimeError) as raised:
                self.check(nm_out=table)
            self.assertIn("pr_chain", str(raised.exception))
        report = self.check(
            nm_out=ALL_EXPORTS.replace(
                "0000000000001300 T pr_chain\n",
                "0" * 16 + " T pr_chain@@VERSION_1\n",
            )
        )
        self.assertEqual(report["compact_chain"]["exports"], ["pr_chain"])

    def test_check_refuses_a_table_read_without_the_dynamic_flag(self):
        # The nm stand-in exits 2 unless -D is present, so a static-globals
        # inspection cannot pass the gate.
        for module in ("compact_air", "compact_chain"):
            (self.csrc / f"{module}.so").write_text("built\n")
        (self.bin / "nm").write_text(
            NM_STUB.replace('"$arg" = "-D"', '"$arg" = "--forgotten"')
        )
        (self.bin / "nm").chmod(0o755)
        with self.assertRaises(RuntimeError) as raised:
            self.check()
        self.assertIn("cannot inspect", str(raised.exception))

    def test_unset_environment_leaves_the_arm_disabled(self):
        with stubbed_environment():
            os.environ.pop(STEP_ENV, None)
            self.assertIsNone(SAMPLER._directory())
            self.assertIsNone(
                SAMPLER.plan(
                    verify_input=None,
                    sampling_info=None,
                    batch_size=1,
                    vocab_size=SAMPLER.VOCAB,
                    device="cuda",
                    use_rejection_sampling=False,
                )
            )

    def test_package_selects_the_checked_out_csrc(self):
        with stubbed_environment():
            os.environ[STEP_ENV] = "package"
            self.assertEqual(SAMPLER._directory(), str(CSRC))
            os.environ[STEP_ENV] = "/home/dev/screened"
            self.assertEqual(SAMPLER._directory(), "/home/dev/screened")

    def test_package_selection_still_demands_the_pair(self):
        # The gate passes on an explicit directory and the load fails naming
        # the missing library, with no silent fallback to the ordinary arm.
        empty = self.root / "package-csrc"
        empty.mkdir()
        with stubbed_environment():
            os.environ[STEP_ENV] = str(empty)
            with self.assertRaises(RuntimeError) as raised:
                SAMPLER.plan(
                    verify_input=types.SimpleNamespace(
                        tree_topk=1, draft_token_num=SAMPLER.W, max_tree_depth=SAMPLER.W
                    ),
                    sampling_info=types.SimpleNamespace(
                        need_top_k_sampling=True,
                        need_top_p_sampling=True,
                        need_min_p_sampling=False,
                    ),
                    batch_size=1,
                    vocab_size=SAMPLER.VOCAB,
                    device="cuda",
                    use_rejection_sampling=False,
                )
        self.assertIn(str(empty / "compact_air.so"), str(raised.exception))


if __name__ == "__main__":
    unittest.main()
