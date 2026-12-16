"""CPU-only packaging checks for the Rust tree core step and the image check.

Nothing here runs a real cargo, compiles a crate, builds an image or touches a
GPU: a stand-in cargo script in a stand-in venv records the invocation and the
disposable target directory the packaging step hands it, and leaves behind the
artifact it promises; the container recipe, the crate manifests and the
installed-image check are read as text. The real compile, the import of the
result against the pinned torch and the private image are qualified separately.
"""

import importlib.util
import json
import os
import re
import shutil
import stat
import sys
import tempfile
from pathlib import Path

import pytest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

REPO = Path(__file__).resolve().parents[4]
CRATE = REPO / "rust" / "mem-cache"
HEADER = CRATE / "torch_2_13_compat.h"
DOCKERFILE = REPO / "docker" / "pennyroyal" / "Dockerfile"
CHECK = REPO / "docker" / "pennyroyal" / "check_install.py"
LOADER = REPO / "python/sglang/srt/mem_cache/rust_tree_core/extension.py"
STEP = REPO / "scripts/pennyroyal/rust_tree/install.py"
CARGO_ARGUMENTS = ["build", "--release", "--locked", "--features", "python-extension"]


def step():
    spec = importlib.util.spec_from_file_location("penny_rust_tree", STEP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def container_check():
    spec = importlib.util.spec_from_file_location("penny_container_check", CHECK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def instructions(text: str) -> list[str]:
    """The file's Dockerfile instructions, each continued line joined."""
    return re.sub(r"\\\n\s*", " ", text).splitlines()


def dnf_packages(section: str) -> set:
    """The package names of the first dnf install command of a stage."""
    joined = re.sub(r"\\\n\s*", " ", section)
    command = re.search(r"dnf install[^\n]*", joined).group(0)
    return {
        name
        for name in command.split()
        if re.fullmatch(r"[a-z0-9][a-z0-9+-]*", name)
    }


def stub_environment(root: Path, *, artifact: str = "", exit_code: int = 0) -> dict:
    """A stand-in cargo, a stand-in venv, and the environment of a clean build.

    The step composes the environment it runs cargo in, and the first entry of
    that PATH is the interpreter's own directory -- so the stub and the
    interpreter it is asked to build against share this one directory, and no
    cargo installed on the host can answer in its place. The caller's CXXFLAGS,
    VIRTUAL_ENV and CARGO_BUILD_TARGET are dropped so every expectation is the
    environment the step was asked to build rather than the accident of the one
    it runs in. The two `python` names are placeholders: the compile half only
    names its interpreter, and the check half fails before it would run one.
    """
    directory = root / "bin"
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("python", "python3"):
        placeholder = directory / name
        placeholder.write_text("#!/bin/sh\nexit 0\n")
        placeholder.chmod(0o755)
    script = directory / "cargo"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "KEYS = ('CARGO_BUILD_TARGET', 'CARGO_TARGET_DIR', 'CXXFLAGS', 'PATH',\n"
        "        'PYO3_PYTHON', 'VIRTUAL_ENV', 'LIBTORCH_USE_PYTORCH',\n"
        "        'LIBTORCH_BYPASS_VERSION_CHECK')\n"
        "pathlib.Path(os.environ['CARGO_STUB_LOG']).write_text(json.dumps({\n"
        "    'argv': sys.argv[1:], 'cwd': os.getcwd(),\n"
        "    'env': {key: os.environ.get(key) for key in KEYS}}))\n"
        "if os.environ.get('CARGO_STUB_ARTIFACT'):\n"
        "    release = pathlib.Path(os.environ['CARGO_TARGET_DIR']) / 'release'\n"
        "    release.mkdir(parents=True, exist_ok=True)\n"
        "    (release / 'libmem_cache.so').write_text(\n"
        "        os.environ['CARGO_STUB_ARTIFACT'])\n"
        "raise SystemExit(int(os.environ.get('CARGO_STUB_EXIT', '0')))\n"
    )
    script.chmod(0o755)
    environment = {
        key: value
        for key, value in os.environ.items()
        if key not in {"CARGO_BUILD_TARGET", "CXXFLAGS", "VIRTUAL_ENV"}
    }
    environment["PATH"] = os.pathsep.join([str(directory), environment["PATH"]])
    environment["CARGO_TARGET_DIR"] = str(root / "target")
    environment["CARGO_STUB_LOG"] = str(root / "invocation.json")
    environment["CARGO_STUB_ARTIFACT"] = artifact
    environment["CARGO_STUB_EXIT"] = str(exit_code)
    return environment


def logged(root: Path) -> dict:
    return json.loads((root / "invocation.json").read_text())


def the_build(root: Path, environment: dict, interpreter: str = "") -> Path:
    """Run the compile half of the step against the stub, in the stand-in venv."""
    return step().build(
        crate=CRATE,
        package_root=root / "pkg",
        interpreter=interpreter or str(root / "bin" / "python"),
        environ=environment,
    )


def test_compile_uses_the_crate_lock_and_its_declared_production_feature(tmp_path):
    installed = the_build(tmp_path, stub_environment(tmp_path, artifact="tree"))
    assert installed.is_file()
    entry = logged(tmp_path)
    assert entry["argv"] == CARGO_ARGUMENTS
    # Its own workspace: the root rust/ workspace is a different PyO3 and tch pin.
    assert Path(entry["cwd"]) == CRATE
    assert entry["env"]["LIBTORCH_USE_PYTORCH"] == "1"
    assert entry["env"]["LIBTORCH_BYPASS_VERSION_CHECK"] == "1"
    assert entry["env"]["CXXFLAGS"] == f"-include {HEADER}"
    # A target triple would move the artifact out of this step's reach.
    assert entry["env"]["CARGO_BUILD_TARGET"] is None
    assert HEADER.is_file()
    assert (CRATE / "Cargo.lock").is_file()


def test_the_interpreter_directory_leads_and_the_stub_answers_for_cargo(tmp_path):
    the_build(tmp_path, stub_environment(tmp_path, artifact="tree"))
    entry = logged(tmp_path)["env"]
    directory = tmp_path / "bin"
    assert entry["PYO3_PYTHON"] == str(directory / "python")
    # torch-sys resolves the interpreter through PATH, as `python` under a
    # VIRTUAL_ENV and as `python3` without one, so the interpreter's own
    # directory has to lead it -- and that leaves no room for a host cargo.
    assert entry["PATH"].startswith(f"{directory}{os.pathsep}")
    assert Path(shutil.which("cargo", path=entry["PATH"])) == directory / "cargo"
    assert entry["VIRTUAL_ENV"] == str(tmp_path)


def test_a_standalone_interpreter_is_named_by_its_python3(tmp_path):
    values = stub_environment(tmp_path, artifact="tree")
    standalone = tmp_path / "standalone"
    standalone.mkdir()
    interpreter = standalone / "python3"
    interpreter.write_text("#!/bin/sh\nexit 0\n")
    interpreter.chmod(0o755)
    the_build(tmp_path, values, interpreter=str(interpreter))
    entry = logged(tmp_path)["env"]
    # No `python` beside it, so no VIRTUAL_ENV naming a venv that is not one.
    assert entry["PYO3_PYTHON"] == str(interpreter)
    assert entry["VIRTUAL_ENV"] is None
    assert Path(shutil.which("cargo", path=entry["PATH"])) == tmp_path / "bin/cargo"


def test_a_caller_flag_stands_beside_the_bundled_compat_header(tmp_path):
    values = stub_environment(tmp_path, artifact="tree") | {"CXXFLAGS": "-O2"}
    the_build(tmp_path, values)
    assert logged(tmp_path)["env"]["CXXFLAGS"] == f"-O2 -include {HEADER}"


def test_the_shared_object_lands_where_the_loader_imports_it(tmp_path):
    installed = the_build(tmp_path, stub_environment(tmp_path, artifact="radix tree"))
    expected = "pkg/sglang/srt/mem_cache/rust_tree_core/mem_cache.so"
    assert installed == tmp_path / expected
    assert installed.read_text() == "radix tree"
    assert installed.stat().st_mode & stat.S_IXOTH
    module = step().crate_metadata()["module"]
    assert step().installed_module_path(module) == LOADER.with_name("mem_cache.so")
    # In the checkout itself that is the one file the loader imports by name, and
    # it is ignored, so building it cannot make the image source look dirty.
    assert "mem_cache.so" in (LOADER.parent / ".gitignore").read_text()


def test_a_cargo_that_produces_nothing_is_reported(tmp_path):
    try:
        the_build(tmp_path, stub_environment(tmp_path))
    except RuntimeError as exc:
        text = str(exc)
    else:
        raise AssertionError("a cargo that writes no artifact must fail the step")
    target = Path(logged(tmp_path)["env"]["CARGO_TARGET_DIR"])
    assert "cargo exited 0 without producing" in text
    assert str(target / "release/libmem_cache.so") in text
    # A failed compile leaves no target directory behind for the next one to
    # inherit an answer from.
    assert not target.exists()


def test_every_install_compiles_in_a_fresh_target_under_the_callers_parent(tmp_path):
    values = stub_environment(tmp_path, artifact="tree")
    parent = Path(values["CARGO_TARGET_DIR"])
    assert not parent.exists()
    the_build(tmp_path, values)
    first = Path(logged(tmp_path)["env"]["CARGO_TARGET_DIR"])
    assert first.name.startswith("penny-rust-tree-")
    assert first != parent and first.is_relative_to(parent)
    assert parent.is_dir()
    assert not first.exists(), "the target directory is discarded once installed"

    (parent / "keep.txt").write_text("objects this step does not own")
    the_build(tmp_path, values)
    second = Path(logged(tmp_path)["env"]["CARGO_TARGET_DIR"])
    assert second != first and not second.exists()
    assert (parent / "keep.txt").read_text() == "objects this step does not own"


def test_with_no_parent_named_the_target_is_a_system_temporary_directory(tmp_path):
    values = {
        key: value
        for key, value in stub_environment(tmp_path, artifact="tree").items()
        if key != "CARGO_TARGET_DIR"
    }
    the_build(tmp_path, values)
    entry = logged(tmp_path)["env"]
    target = Path(entry["CARGO_TARGET_DIR"])
    assert target.name.startswith("penny-rust-tree-")
    assert target.parent == Path(tempfile.gettempdir())
    assert not target.exists()


def test_the_command_line_installs_and_the_check_only_imports(tmp_path):
    module = step()
    calls = []
    module.build = lambda **kwargs: calls.append("build") or tmp_path / "mem_cache.so"
    module.check = lambda **kwargs: calls.append("check") or {"extension": "imported"}
    argv = sys.argv
    try:
        sys.argv = [str(STEP)]
        assert module.main() == 0
        sys.argv = [str(STEP), "--check"]
        assert module.main() == 0
    finally:
        sys.argv = argv
    # The install builds then verifies; --check is import-only, so it prepares no
    # target directory for a build script to answer from.
    assert calls == ["build", "check", "check"]


def test_a_failing_cargo_names_the_command_and_the_crate(tmp_path):
    try:
        the_build(tmp_path, stub_environment(tmp_path, artifact="tree", exit_code=101))
    except RuntimeError as exc:
        text = str(exc)
    else:
        raise AssertionError("a failed cargo must fail the step")
    assert " ".join(["cargo"] + CARGO_ARGUMENTS) in text
    assert str(CRATE) in text
    assert "exited 101" in text


def test_the_check_names_the_module_that_is_not_installed(tmp_path):
    expected = "pkg/sglang/srt/mem_cache/rust_tree_core/mem_cache.so"
    try:
        step().check(crate=CRATE, package_root=tmp_path / "pkg")
    except RuntimeError as exc:
        text = str(exc)
    else:
        raise AssertionError("a checkout without the built extension must fail")
    assert str(tmp_path / expected) in text
    assert "scripts/pennyroyal/rust_tree/install.py" in text


def test_an_empty_module_is_not_an_installed_extension(tmp_path):
    module = step().crate_metadata()["module"]
    destination = step().installed_module_path(module, tmp_path / "pkg")
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"")
    try:
        step().check(crate=CRATE, package_root=tmp_path / "pkg")
    except RuntimeError as exc:
        assert "is empty" in str(exc)
    else:
        raise AssertionError("a zero-length artifact must fail the check")


def test_the_loader_never_builds_at_runtime():
    text = LOADER.read_text()
    assert "subprocess" not in text
    assert "from sglang.srt.mem_cache.rust_tree_core import mem_cache" in text
    assert "--features python-extension" in text  # the command it tells you to run


def test_the_crate_stays_a_workspace_of_its_own():
    workspace = (REPO / "rust" / "Cargo.toml").read_text()
    assert "mem-cache" not in workspace
    assert '"0.29' in workspace
    crate = (CRATE / "Cargo.toml").read_text()
    assert re.search(r'pyo3 = \{ version = "0\.22', crate)
    # setup.py asks one workspace for its extensions, which is why this step exists.
    setup = (REPO / "python/setup.py").read_text()
    assert '_RUST_WORKSPACE_DIR = _PYTHON_DIR.parent / "rust"' in setup


def test_the_image_builds_both_rust_halves_and_keeps_the_toolchain_out():
    recipe = DOCKERFILE.read_text()
    runtime = recipe.split("FROM base AS runtime", 1)[1]
    build = recipe.split("FROM base AS build", 1)[1].split("FROM scratch", 1)[0]
    assert {"rust", "cargo"} <= dnf_packages(build)
    assert not {"rust", "cargo"} & dnf_packages(runtime)
    editable = next(
        line
        for line in instructions(recipe)
        if "uv pip install" in line and "-e python" in line
    )
    # Only the frontend the image serves: sglang-mm still compiles as the rlib
    # _server links, and the tree core has its own step below.
    assert "SGLANG_BUILD_RUST_EXTS=_server" in editable
    packaging = next(
        line for line in instructions(recipe) if "rust_tree/install.py" in line
    )
    assert ".venv/bin/python" in packaging
    assert "CARGO_TARGET_DIR=/tmp/penny-rust-tree" in packaging
    assert "rm -rf /tmp/penny-rust-tree" in packaging
    assert recipe.index("rust_tree/install.py") < recipe.index("flashinfer/install.py")


def test_the_image_check_requires_both_compiled_modules_and_builds_nothing():
    recipe = CHECK.read_text()
    modules = container_check().RUST_EXTENSIONS
    assert set(modules.values()) == {
        "sglang.srt.rust_extensions._server",
        "sglang.srt.mem_cache.rust_tree_core.mem_cache",
    }
    assert "check_rust_extensions(root)" in recipe
    assert '"rust_extensions": rust_extensions' in recipe
    assert "load_rust_extension" not in recipe
    assert not re.search(r'["\']cargo["\']', recipe)
    # The tree core links LibTorch, so torch has to be resident before it loads.
    assert recipe.index("import torch") < recipe.index("check_rust_extensions(root)")


def test_the_image_check_fails_on_an_unexpected_module_root(tmp_path):
    try:
        container_check().check_rust_extensions(tmp_path)
    except RuntimeError as exc:
        text = str(exc)
    else:
        raise AssertionError("no compiled module may satisfy a stand-in image root")
    assert "sglang.srt" in text
    assert "not importable" in text or "not a compiled extension" in text


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
