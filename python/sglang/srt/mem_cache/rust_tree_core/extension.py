"""Import the prebuilt Rust TreeCore extension bundled in this package.

Prototype variant of the donor's ``extension.py``: the shared fingerprinted
cargo-build loader is replaced by a direct import of the ``mem_cache.so`` that
was compiled against the active PyTorch and dropped into this package. Nothing
here shells out to cargo, so the extension must be built and installed first:

    cd rust/mem-cache
    LIBTORCH_USE_PYTORCH=1 LIBTORCH_BYPASS_VERSION_CHECK=1 \
      CXXFLAGS="-include $PWD/torch_2_13_compat.h" \
      cargo build --release --features python-extension
    cp target/release/libmem_cache.so \
       ../../python/sglang/srt/mem_cache/rust_tree_core/mem_cache.so
"""

from pathlib import Path

# Loading torch first makes its libtorch dependencies resident before dlopen.
import torch  # noqa: F401

_BUNDLED_SO = Path(__file__).resolve().parent / "mem_cache.so"


def load_tree_core_extension(inspection: bool = False):
    """Import the bundled production binding.

    ``inspection`` (the white-box variant the donor's shared Python/Rust cache
    suite uses) is not bundled here; asking for it fails loudly instead of
    silently falling back to the production bindings.
    """
    if inspection:
        raise NotImplementedError(
            "this build bundles only the production mem_cache.so; the inspection "
            "variant needs `cargo build --features python-extension,inspection` "
            "and a mem_cache_inspection.so next to it"
        )
    try:
        from sglang.srt.mem_cache.rust_tree_core import mem_cache
    except ImportError as exc:
        raise ImportError(
            f"the Rust TreeCore backend needs the prebuilt extension at "
            f"{_BUNDLED_SO}, built from rust/mem-cache against the active torch "
            f"(torch {torch.__version__} here)"
        ) from exc
    return mem_cache


bindings = load_tree_core_extension()

DecLockRefParamsBinding = bindings.DecLockRefParamsBinding
InsertParamsBinding = bindings.InsertParamsBinding
MatchParamsBinding = bindings.MatchParamsBinding
RustBigramUnifiedTreeCoreBinding = bindings.RustBigramUnifiedTreeCoreBinding
RustUnifiedTreeCoreBinding = bindings.RustUnifiedTreeCoreBinding
TreeCoreInitParamsBinding = bindings.TreeCoreInitParamsBinding
