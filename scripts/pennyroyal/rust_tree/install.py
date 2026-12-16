#!/usr/bin/env python3
"""Build the Rust TreeCore extension and install it beside its Python loader.

rust/mem-cache is its own cargo workspace, held apart from the root `rust/` one
until its PyO3 and tch pins can be aligned without conflicting native
`links = "python"` crates (see the comment above its `[workspace]` table).
python/setup.py discovers extensions from the root workspace with
`cargo metadata`, so it cannot see this crate and the editable SGLang install
never builds it. Both Pennyroyal installation paths therefore run this one step
with the target environment's own Python, right after that install:

    python scripts/pennyroyal/rust_tree/install.py           # build and install
    python scripts/pennyroyal/rust_tree/install.py --check   # verify it

The compile is the one documented in rust/mem-cache/README.md, with the crate's
own lock, its production feature and its bundled PyTorch 2.13 compatibility
header -- all three read from the crate's [package.metadata.sglang] block, the
same block setup.py trusts for the crates it can discover:

    cd rust/mem-cache
    LIBTORCH_USE_PYTORCH=1 LIBTORCH_BYPASS_VERSION_CHECK=1 \
      CXXFLAGS="-include <crate>/torch_2_13_compat.h" \
      cargo build --release --locked --features python-extension

LibTorch and the Python headers come from the interpreter running this script,
not from whatever `python3` is first on PATH: torch-sys looks that interpreter
up as `python` when VIRTUAL_ENV is set and as `python3` otherwise, always
through PATH, so the step puts the interpreter's own directory first on PATH and
names it in PYO3_PYTHON; the report names the torch the result came from. The
shared object carries no rpath to it: its LibTorch dependencies have to be
resident before it is loaded, which is why the loader that imports it takes torch
first.

What cargo writes is installed at the import path the crate declares, under the
package root of this checkout, as the plain shared object that
python/sglang/srt/mem_cache/rust_tree_core/extension.py imports:

    python/sglang/srt/mem_cache/rust_tree_core/mem_cache.so

Nothing falls back and nothing is inferred: a missing manifest, lock, feature,
header, artifact or import names the input that is missing. No Cargo is needed at
runtime -- the image check imports this file, it never builds it -- and the two
Rust workspaces stay independent.

An install always compiles into a fresh empty cargo target directory of its own,
removed once the module is installed. The pinned torch-sys build script tracks
none of PATH, VIRTUAL_ENV or its PyTorch inputs, so a reused target directory can
reply with a torch-sys build that never saw this torch, and cargo then recompiles
only the crates below it -- an import that succeeds on a compatible version
proves nothing about the headers and libraries it was built against. Set
CARGO_TARGET_DIR to choose the parent of that directory rather than the system
temporary directory; the parent and anything already in it survive, as the
container build relies on. --check is import-only and touches no target
directory. The build tools themselves stay in the build stage.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
CRATE_ROOT = REPO_ROOT / "rust" / "mem-cache"
PACKAGE_ROOT = REPO_ROOT / "python"


def fail(message: str) -> RuntimeError:
    return RuntimeError(message)


def shared_object_suffix() -> str:
    if sys.platform == "win32":
        return ".dll"
    if sys.platform == "darwin":
        return ".dylib"
    return ".so"


def crate_metadata(crate: Path = CRATE_ROOT) -> dict:
    """The one description of this extension, from the crate that builds it."""
    manifest = crate / "Cargo.toml"
    if not manifest.is_file():
        raise fail(
            f"no Cargo manifest at {manifest}; the Rust TreeCore crate is part of "
            "this checkout, so this step cannot be skipped"
        )
    document = tomllib.loads(manifest.read_text(encoding="utf-8"))
    package = document.get("package") or {}
    metadata = (package.get("metadata") or {}).get("sglang") or {}
    description = {
        "module": metadata.get("python-module"),
        "features": list(metadata.get("features") or ()),
        "header": metadata.get("torch-compat-header"),
        "library": (document.get("lib") or {}).get("name"),
    }
    missing = [key for key, value in description.items() if not value]
    if missing:
        raise fail(
            f"{manifest} must declare {', '.join(missing)} under "
            "[package.metadata.sglang] for this build step"
        )
    header = crate / description["header"]
    if not header.is_file():
        raise fail(
            f"{manifest} declares the compatibility header {description['header']}, "
            f"which is not at {header}"
        )
    if not (crate / "Cargo.lock").is_file():
        raise fail(
            f"{crate / 'Cargo.lock'} is required: this step builds with "
            "`cargo build --locked` so the crate pins are the reviewed ones"
        )
    description["header"] = str(header)
    return description


def installed_module_path(module: str, package_root: Path = PACKAGE_ROOT) -> Path:
    """The package-local shared object an importable module name resolves to."""
    return package_root.joinpath(*module.split(".")).with_suffix(shared_object_suffix())


def build_environment(
    description: dict,
    interpreter: str = sys.executable,
    environ: dict = os.environ,
) -> dict:
    """Cargo's environment, with LibTorch and the headers pinned to one interpreter."""
    environment = dict(environ)
    directory = Path(interpreter).parent
    search = [str(directory)]
    search += [
        entry for entry in environment.get("PATH", "").split(os.pathsep) if entry
    ]
    environment["PATH"] = os.pathsep.join(search)
    environment["PYO3_PYTHON"] = str(interpreter)
    # torch-sys picks `python` under VIRTUAL_ENV and `python3` without it, and
    # resolves either through PATH, whose first entry is the directory above.
    # A venv always carries `python`; an interpreter that is not in one is found
    # by the `python3` name instead of by a VIRTUAL_ENV that names no venv.
    if (directory / "python").exists():
        environment["VIRTUAL_ENV"] = str(directory.parent)
    else:
        environment.pop("VIRTUAL_ENV", None)
    environment["LIBTORCH_USE_PYTORCH"] = "1"
    environment["LIBTORCH_BYPASS_VERSION_CHECK"] = "1"
    flags = environment.get("CXXFLAGS", "")
    environment["CXXFLAGS"] = f"{flags} -include {description['header']}".strip()
    return environment


def release_directory(environment: dict, crate: Path) -> Path:
    """Where cargo puts the release artifact for this environment."""
    target = Path(environment.get("CARGO_TARGET_DIR") or crate / "target")
    if not target.is_absolute():
        target = crate / target
    if triple := environment.get("CARGO_BUILD_TARGET"):
        target = target / triple
    return target / "release"


TARGET_PREFIX = "penny-rust-tree-"


def fresh_target_directory(environ: dict, crate: Path = CRATE_ROOT):
    """One empty cargo target directory, discarded when the caller is done with it.

    A compile that reuses a target directory can inherit a build-script answer
    from another interpreter's torch, because the pinned torch-sys does not track
    the inputs that decide it -- so nothing is reused here. A caller that names
    CARGO_TARGET_DIR gets its child, and keeps the directory and everything else
    already in it.
    """
    parent = environ.get("CARGO_TARGET_DIR")
    if parent is not None:
        parent = Path(parent)
        if not parent.is_absolute():
            parent = crate / parent
        parent.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix=TARGET_PREFIX, dir=parent)


def build(
    crate: Path = CRATE_ROOT,
    package_root: Path = PACKAGE_ROOT,
    interpreter: str = sys.executable,
    environ: dict = os.environ,
) -> Path:
    """Compile the crate with its production feature and stage it in the package."""
    description = crate_metadata(crate)
    environment = build_environment(description, interpreter, environ)
    command = [
        "cargo",
        "build",
        "--release",
        "--locked",
        "--features",
        ",".join(description["features"]),
    ]
    destination = installed_module_path(description["module"], package_root)
    # Fresh every time, and removed below as soon as the artifact is installed:
    # see the note on the pinned torch-sys build script at the top of this file.
    with fresh_target_directory(environ, crate) as target:
        environment["CARGO_TARGET_DIR"] = target
        try:
            result = subprocess.run(command, cwd=crate, env=environment)
        except OSError as exc:
            raise fail(
                "the Rust TreeCore extension needs cargo, which did not run: "
                f"{exc.__class__.__name__}: {exc}"
            ) from exc
        if result.returncode:
            raise fail(
                f"`{' '.join(command)}` in {crate} exited {result.returncode}; the "
                "output above is cargo's"
            )
        prefix = "" if shared_object_suffix() == ".dll" else "lib"
        artifact = release_directory(environment, crate) / (
            prefix + description["library"] + shared_object_suffix()
        )
        if not artifact.is_file():
            raise fail(
                f"cargo exited 0 without producing {artifact}, so the crate or the "
                "target directory is not what this step expects"
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, staged = tempfile.mkstemp(
            prefix=f".{destination.name}.", dir=destination.parent
        )
        try:
            with os.fdopen(descriptor, "wb") as sink, artifact.open("rb") as source:
                shutil.copyfileobj(source, sink)
            os.chmod(staged, 0o755)
            os.replace(staged, destination)
        finally:
            Path(staged).unlink(missing_ok=True)
    return destination


def check(
    crate: Path = CRATE_ROOT,
    package_root: Path = PACKAGE_ROOT,
    interpreter: str = sys.executable,
    environ: dict = os.environ,
) -> dict:
    """Import the installed extension with that interpreter, no Cargo involved."""
    description = crate_metadata(crate)
    destination = installed_module_path(description["module"], package_root)
    if not destination.is_file():
        raise fail(
            f"{destination} is not installed; build it with "
            f"`{interpreter} scripts/pennyroyal/rust_tree/install.py`"
        )
    if destination.stat().st_size == 0:
        raise fail(f"{destination} is empty, so the build that wrote it did not finish")
    probe = (
        "import importlib, json, torch; "
        f"module = importlib.import_module({description['module']!r}); "
        "print(json.dumps({'extension': module.__file__, 'torch': torch.__version__}))"
    )
    result = subprocess.run(
        [str(interpreter), "-c", probe],
        env=build_environment(description, interpreter, environ),
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise fail(
            f"{destination} does not import with {interpreter} (torch of that "
            f"interpreter included); it needs a rebuild against it:\n"
            f"{(result.stderr or result.stdout).strip()[-2000:]}"
        )
    reported = json.loads(result.stdout.strip().splitlines()[-1])
    if Path(reported["extension"]).resolve() != destination.resolve():
        raise fail(
            f"{description['module']} imported {reported['extension']} instead of "
            f"the {destination} this step installs"
        )
    return reported


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the installed extension instead of building it",
    )
    arguments = parser.parse_args()
    if not arguments.check:
        build()
    print(json.dumps(check(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
