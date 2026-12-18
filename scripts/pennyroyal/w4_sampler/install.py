#!/usr/bin/env python3
"""Build the screened W4 verify pair into the selected SGLang package.

The two tested sources under ``python/sglang/srt/speculative/csrc`` compile
into ``compact_air.so`` and ``compact_chain.so`` beside themselves:

    <package>/sglang/srt/speculative/csrc/compact_{air,chain}.so

Both Pennyroyal installation paths run this one step with the target
environment's own Python, after the FlashInfer packaging step:

    python scripts/pennyroyal/w4_sampler/install.py           # build and install
    python scripts/pennyroyal/w4_sampler/install.py --check   # verify it

The build is the recorded screened recipe:

    nvcc -O3 -arch=sm_120a --expt-relaxed-constexpr --extended-lambda \
         -shared -Xcompiler -fPIC -I <flashinfer package>/data/include

plus one per-source flag: --use_fast_math goes to compact_air.cu alone.
The tested 13.4 AIR binary carries rcp.approx.ftz.f32 and add.ftz.f32, and
fast math reproduces its SASS word for word; compact_chain.cu matched without
it and must not be given it.

Both sources include ``<flashinfer/...>`` headers, so that directory is the
flashinfer of the interpreter running this script, resolved without imports and
without a GPU, and its version must be the accepted pin in
``scripts/pennyroyal/flashinfer/accepted-sources.json`` (0.7.5.post1): that is
the header set the pair was screened against. nvcc comes from CUDACXX, then
CUDA_HOME/bin/nvcc, then PATH; a named CUDAHOSTCXX goes out as an explicit
-ccbin, so the host side binds to the compiler the environment already names.
The package is this checkout's own ``python/`` tree -- what the editable
install or PYTHONPATH selects as ``sglang``, and what penny_w4_sampler.py
resolves ``SGLANG_PENNY_W4_SAMPLER_DIR=package`` against -- so the runtime
loads exactly the pair installed here and no host path is recorded.

The pair is fail-closed as a unit: a missing source, a missing or mismatched
FlashInfer, an unfound compiler, a failing build and a staged object that does
not export what the sampler binds each name the input that moved and stop, and
both staged builds are export-checked before either install replaces the pair,
so a failed second build leaves an installed pair alone. --check asks presence
and the dynamic exports (``pr_air_w4`` and ``pr_air_blocks``, ``pr_chain``)
from the installed files, with nm alone; it cannot tell the newest build of
those exports from an older one, and claims nothing beyond them.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from importlib.util import find_spec
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PACKAGE_ROOT = REPO_ROOT / "python"
FLASHINFER_SOURCE = (
    REPO_ROOT / "scripts" / "pennyroyal" / "flashinfer" / "accepted-sources.json"
)

# The recipe common to both sources; PAIR carries each source's one extra flag.
BUILD_FLAGS = (
    "-O3",
    "-arch=sm_120a",
    "--expt-relaxed-constexpr",
    "--extended-lambda",
    "-shared",
    "-Xcompiler",
    "-fPIC",
)

# module -> (source beside it is installed, symbols the sampler binds, extra flags)
PAIR = {
    "compact_air": (
        "compact_air.cu",
        ("pr_air_w4", "pr_air_blocks"),
        ("--use_fast_math",),
    ),
    "compact_chain": ("compact_chain.cu", ("pr_chain",), ()),
}


def fail(message: str) -> RuntimeError:
    return RuntimeError(message)


def resolve_nvcc(environ: dict) -> str:
    """nvcc as the environment names it: CUDACXX, then CUDA_HOME, then PATH."""
    named = environ.get("CUDACXX") or ""
    if not named and environ.get("CUDA_HOME"):
        named = str(Path(environ["CUDA_HOME"]) / "bin" / "nvcc")
    found = (
        named
        if Path(named).is_file()
        else shutil.which(named or "nvcc", path=environ.get("PATH"))
    )
    if not found:
        raise fail(
            "no CUDA compiler: set CUDACXX or CUDA_HOME to the toolkit, or put "
            "nvcc on PATH; the pair is compiled at install time, never shipped "
            "as source"
        )
    return str(found)


def locate_flashinfer() -> Path:
    """The flashinfer package of the interpreter running this script."""
    spec = find_spec("flashinfer")
    search = list(spec.submodule_search_locations or ()) if spec else []
    if not search:
        raise fail(f"flashinfer-python is not installed for {sys.executable}")
    return Path(search[0]).resolve()


def accepted_flashinfer(package: Path) -> tuple[str, Path]:
    """The accepted version and header directory of the located FlashInfer.

    The version is read from the distribution metadata beside the package, the
    same way the FlashInfer packaging step reads its pin, and the accepted
    value is the one that manifest already records rather than a second pin.
    """
    wanted = json.loads(FLASHINFER_SOURCE.read_text())["flashinfer_python"]
    version = ""
    for info in sorted(package.parent.glob("flashinfer_python-*.dist-info")):
        for line in (info / "METADATA").read_text().splitlines():
            if line.startswith("Version: "):
                version = line[len("Version: ") :]
    if not version:
        raise fail(f"{package} has no flashinfer_python .dist-info beside it")
    if version != wanted:
        raise fail(
            f"{package} is flashinfer-python {version}, not the accepted "
            f"{wanted} the pair was screened against"
        )
    include = package / "data" / "include"
    if not include.is_dir():
        raise fail(
            f"{include} is not a directory; both sources include "
            "<flashinfer/...> headers from it"
        )
    return version, include


def nvcc_argv(
    compiler: str,
    include: Path,
    host_compiler: str,
    source: Path,
    destination: Path,
    extra_flags: tuple = (),
) -> list[str]:
    """One build of the recipe; CUDAHOSTCXX travels as an explicit -ccbin."""
    return [
        compiler,
        *BUILD_FLAGS,
        *extra_flags,
        *(["-ccbin", host_compiler] if host_compiler else []),
        "-I",
        str(include),
        "-o",
        str(destination),
        str(source),
    ]


def _install(staged: Path, destination: Path) -> None:
    """Move one built module to its package path, visible whole or not at all."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", dir=destination.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as sink, staged.open("rb") as built:
            shutil.copyfileobj(built, sink)
        os.chmod(temporary, 0o755)
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)


def build(
    package_root: Path = PACKAGE_ROOT,
    flashinfer_package: Path | None = None,
    environ: dict = os.environ,
    nvcc: str | None = None,
) -> dict:
    """Compile both sources of the pair and install them beside those sources."""
    csrc = package_root / "sglang" / "srt" / "speculative" / "csrc"
    missing = [
        source for source, _, _ in PAIR.values() if not (csrc / source).is_file()
    ]
    if missing:
        raise fail(
            f"{csrc} lacks {', '.join(sorted(missing))}: the pair is the tested "
            "sources of this checkout, so a build without one of them is a wrong "
            "checkout, not a step to skip"
        )
    package = flashinfer_package or locate_flashinfer()
    version, include = accepted_flashinfer(package)
    compiler = nvcc or resolve_nvcc(environ)
    host_compiler = environ.get("CUDAHOSTCXX", "")
    installed = {}
    with tempfile.TemporaryDirectory(prefix="pennyroyal-w4-sampler-") as work:
        staged = {module: Path(work) / f"{module}.so" for module in PAIR}
        # Both builds happen, and both staged objects carry the exports the
        # sampler binds, before either install touches the pair: a failed or
        # foreign second build leaves an installed pair exactly as it was.
        for module, (source, symbols, extra_flags) in PAIR.items():
            argv = nvcc_argv(
                compiler,
                include,
                host_compiler,
                csrc / source,
                staged[module],
                extra_flags,
            )
            try:
                result = subprocess.run(argv, env=environ)
            except OSError as exc:
                raise fail(
                    f"{compiler} did not run: {exc.__class__.__name__}: {exc}"
                ) from exc
            if result.returncode:
                raise fail(
                    f"`{' '.join(argv)}` exited {result.returncode}; the output "
                    "above is nvcc's"
                )
            if not staged[module].is_file() or staged[module].stat().st_size == 0:
                raise fail(
                    f"{compiler} exited 0 without producing {source} -> {module}.so"
                )
            require_exports(staged[module], source, symbols, environ=environ)
        for module in PAIR:
            destination = csrc / f"{module}.so"
            _install(staged[module], destination)
            installed[module] = str(destination)
    return {
        "nvcc": compiler,
        "host_compiler": host_compiler or "nvcc default",
        "flashinfer": {"version": version, "include": str(include)},
        "installed": installed,
    }


def exported_symbols(nm: str, library: Path, environ: dict = os.environ) -> set[str]:
    """The functions one shared object exports dynamically, by nm alone.

    ctypes' plain lookup resolves an unversioned name or a default GNU
    version, so only those pass: a non-default version (name@VERSION_1) is
    visible to nm and invisible to ctypes, and a data symbol binds as the
    wrong kind. Anything else -- type, version, shape -- is not an export.
    """
    result = subprocess.run(
        [nm, "-D", "--defined-only", "--extern-only", str(library)],
        check=True,
        capture_output=True,
        text=True,
        env=environ,
    )
    symbols = set()
    for fields in (line.split() for line in result.stdout.splitlines()):
        if len(fields) < 3 or fields[-2] not in ("T", "W"):
            continue
        name = fields[-1]
        plain, defaulted, _ = name.partition("@@")
        if not defaulted and "@" in name:
            continue
        symbols.add(plain)
    return symbols


def require_exports(
    library: Path,
    source: str,
    symbols: tuple,
    nm: str = "nm",
    environ: dict = os.environ,
) -> None:
    """Require every symbol the sampler binds to be a bound-resolvable export."""
    try:
        exported = exported_symbols(nm, library, environ)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise fail(f"{nm} cannot inspect {library}: {exc}") from exc
    absent = [symbol for symbol in symbols if symbol not in exported]
    if absent:
        raise fail(
            f"{library} does not export {', '.join(absent)}, so it is not the "
            f"build of {source} the sampler binds"
        )


def check(
    package_root: Path = PACKAGE_ROOT,
    nm: str = "nm",
    environ: dict = os.environ,
) -> dict:
    """Require both installed libraries to be present and to export the bindings.

    Presence and dynamic exports only: a stale library that still carries the
    bound symbols passes, and this step claims nothing further.
    """
    csrc = package_root / "sglang" / "srt" / "speculative" / "csrc"
    report = {}
    for module, (source, symbols, _) in PAIR.items():
        library = csrc / f"{module}.so"
        if not library.is_file():
            raise fail(
                f"{library} is not installed; build it with "
                f"`{sys.executable} scripts/pennyroyal/w4_sampler/install.py`"
            )
        if library.stat().st_size == 0:
            raise fail(f"{library} is empty, so the build that wrote it did not finish")
        require_exports(library, source, symbols, nm=nm, environ=environ)
        report[module] = {"path": str(library), "exports": list(symbols)}
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the installed pair instead of building it",
    )
    arguments = parser.parse_args()
    if not arguments.check:
        build()
    print(json.dumps(check(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
