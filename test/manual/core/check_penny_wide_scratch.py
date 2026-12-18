"""CPU-only checks for the wide W8A16 split-K scratch bound.

``hillclimb_wide_gemm`` reserves one fp32 partial buffer per ``scratch_slot`` for its
split-K family. The reservation used to be a flat ``1 << 22`` fp32 (16 MiB per slot)
for a table that asks for one multi-split plan; the bound is now derived from that
table, so what is held here is the arithmetic of the bound and the refusal of
anything outside it, on the host only:

* the derived bound equals the widest multi-split entry of ``TUNED``, recomputed here
  from the kernel's own layout (n blocks x SPLITS x M_PAD x BLOCK_N, the last N block
  rounded up), and it covers every plan ``plan`` can return -- each table entry, the
  bucket-48 calls that run the 64-row entry, and the untuned fallback, which needs no
  storage at all;
* rounded N: a weight whose rows are not a multiple of BLOCK_N is charged the whole
  last block, a plan that fills the buffer exactly fits, and one block wider does not;
* a single-split plan needs nothing and is never refused by the bound, whatever its N
  block count, because that path writes ``y`` from its accumulator and touches neither
  partials nor counters;
* an explicit ``cfg`` past the bound is refused before launch, through the public
  entry point, with an ``assert``-stripping ``-O`` interpreter, and nothing is
  allocated for the launch that was refused -- and the bound is read off the tile
  settings, so a cfg that reaches the split-K launcher under the legacy numeric
  family tag is refused the same way and one inside it still reaches the scratch;
* both slots exist -- the slot count is the shared kernel's own -- at the derived size
  and byte count, and they are separate allocations with separate counter arrays, so
  the alternate-stream shared expert cannot write over the slot the main stream is
  fixing up.

Numerics, CUDA-graph capture and the split-K fixup itself are qualified on the device
and are not claimed by this file. ``triton`` is the one import that is faked (it is
only used for ``cdiv`` and the kernel decorators here); ``torch`` is the real CPU
build. Standalone, not pytest::

    python3     test/manual/core/check_penny_wide_scratch.py
    python3 -O  test/manual/core/check_penny_wide_scratch.py
"""

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[3]
KERNELS = REPO / "python" / "sglang" / "kernels"
GEMV = REPO / "python" / "sglang" / "srt" / "layers" / "quantization" / "w8a16_gemv.py"

#: 80 n blocks x 2 splits x 64 rows x 32 wide, from the one multi-split TUNED entry.
EXPECTED_FLOATS = 327680
EXPECTED_BYTES = EXPECTED_FLOATS * 4  # 1.25 MiB per slot, was 16 MiB


def _stub(name, **attrs):
    module = types.ModuleType(name)
    module.__path__ = []
    module.__dict__.update(attrs)
    sys.modules[name] = module
    return module


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_modules():
    """The real wide-gemm module and the shared kernel it launches, over a faked triton."""
    language = _stub("triton.language", constexpr=object)
    _stub("triton.language.extra", __path__=[])
    _stub(
        "triton.language.extra.cuda",
        gdc_wait=lambda: None,
        gdc_launch_dependents=lambda: None,
    )
    _stub(
        "triton",
        language=language,
        jit=lambda fn: fn,
        cdiv=lambda a, b: -(-a // b),
    )
    for package in ("sglang", "sglang.srt", "sglang.kernels", "sglang.srt.layers"):
        _stub(package)
    _stub("sglang.srt.environ", envs=types.SimpleNamespace())
    _stub("sglang.srt.layers.quantization")
    sys.modules["sglang.srt.layers"].quantization = sys.modules[
        "sglang.srt.layers.quantization"
    ]
    pdl = _load("sglang.kernels.triton_pdl", KERNELS / "triton_pdl.py")
    sys.modules["sglang.kernels"].triton_pdl = pdl
    gemv = _load("sglang.srt.layers.quantization.w8a16_gemv", GEMV)
    sys.modules["sglang.srt.layers.quantization"].w8a16_gemv = gemv
    wide = _load(
        "hillclimb_wide_gemm",
        KERNELS / "ops" / "gemm" / "hillclimb_wide_gemm.py",
    )
    return gemv, wide


def _need(N, cfg):
    """The bound, recomputed the long way round so the check is not the code.

    Tag-aware like the table filter, tag-free like the launcher: only a split-K entry
    with more than one K split asks for anything, and the tile family writes no
    partial at all.
    """
    if cfg[0] != "splitk" or cfg[3] == 1:
        return 0
    return -(-N // cfg[1]) * cfg[3] * cfg[6] * cfg[1]


def _multi_split(wide):
    return {
        key: cfg for key, cfg in wide.TUNED.items() if cfg[0] == "splitk" and cfg[3] > 1
    }


def check_bound_is_the_widest_multi_split_plan(env):
    wide = env.wide
    assert wide._WS_FLOATS == EXPECTED_FLOATS, wide._WS_FLOATS
    entries = _multi_split(wide)
    assert len(entries) == 1, entries
    for (N, _K, mb), cfg in entries.items():
        assert (N, mb) == (2560, 64) and cfg == ("splitk", 32, 256, 2, 4, 3, 64), cfg
        assert (
            wide._splitk_need(N, cfg[1], cfg[3], cfg[6])
            == _need(N, cfg)
            == EXPECTED_FLOATS
        )
    # Nothing else in the table asks for the buffer at all, the single-split split-K
    # entry included: it writes ``y`` from its accumulator.
    for key, cfg in wide.TUNED.items():
        if cfg not in entries.values():
            assert _need(key[0], cfg) == 0, (key, cfg)
            if cfg[0] == "splitk":
                assert wide._splitk_need(key[0], cfg[1], cfg[3], cfg[6]) == 0, (
                    key,
                    cfg,
                )


def check_every_plan_the_table_can_select_fits(env):
    wide = env.wide
    for (N, K, mb), cfg in wide.TUNED.items():
        for M in ({32: 17, 48: 33, 64: 49}[mb], mb):
            assert wide.plan(M, N, K) == cfg, (M, N, K, cfg)
            assert cfg[0] == "tile" or wide._splitk_fits(N, cfg), (M, N, K, cfg)
            assert _need(N, cfg) <= wide._WS_FLOATS, (M, N, K, cfg)
    # The bucket-48 calls that fall through, and an untuned shape: both covered, the
    # second by writing no partial at all.
    assert wide.plan(40, 2560, 6144) == wide.TUNED[(2560, 6144, 64)]
    assert wide.plan(40, 1234, 5678) == ("tile", 16, 64, 128, 4, 3)
    assert _need(1234, wide.plan(40, 1234, 5678)) == 0
    # And the bound is what the widest of those plans needs, not less and not more.
    assert wide._WS_FLOATS == max(
        _need(N, wide.plan(M, N, K))
        for (N, K, mb), _cfg in wide.TUNED.items()
        for M in (17, 33, 49, 64)
    )


def check_rounded_n_blocks_and_the_exact_edge(env):
    wide = env.wide
    # Not a multiple of BLOCK_N: the straggler rows are charged a whole block.
    cfg = ("splitk", 64, 128, 2, 4, 3, 64)
    assert (
        wide._splitk_need(2600, cfg[1], cfg[3], cfg[6])
        == _need(2600, cfg)
        == 41 * 2 * 64 * 64
    )
    assert wide._splitk_need(2561, 64, 2, 64) == wide._splitk_need(2624, 64, 2, 64)
    # The TUNED shape fills the buffer exactly; one more N block, same plan, is out.
    tuned = wide.TUNED[(2560, 6144, 64)]
    assert wide._splitk_fits(2560, tuned) and wide._splitk_fits(2560 - 31, tuned)
    assert not wide._splitk_fits(2560 + 1, tuned), "the bound is one block too loose"
    assert (
        wide._splitk_need(2592, tuned[1], tuned[3], tuned[6])
        == EXPECTED_FLOATS + 2 * 64 * 32
    )


def check_single_split_needs_no_storage(env):
    wide = env.wide
    assert wide.TUNED[(16384, 2560, 64)] == ("splitk", 128, 128, 1, 8, 3, 64)
    for N in (16384, 2560, 200000):  # 200000: past the counter array, SPLITS == 1
        cfg = ("splitk", 128, 128, 1, 8, 3, 64)
        assert wide._splitk_need(N, cfg[1], cfg[3], cfg[6]) == 0, N
        assert wide._splitk_fits(N, cfg), N
    # A multi-split plan wider than the counters is still refused, as before.
    assert not wide._splitk_fits(200000, ("splitk", 32, 128, 2, 4, 3, 64))


def _refused(wide, x, w, scale, cfg):
    try:
        wide.w8a16_gemv_wide(x, w, scale, cfg=cfg)
    except ValueError as error:
        return str(error)
    raise AssertionError(f"an oversize cfg launched: {cfg}")


def _same_ws(wide, before):
    """No new workspace, and no entry swapped out for a freshly sized one."""
    return len(wide._WS) == len(before) and all(
        wide._WS.get(key) is value for key, value in before.items()
    )


def check_oversize_explicit_cfg_is_refused_before_launch(env):
    wide = env.wide
    import torch

    # An oversize multi-split plan: same BLOCK_N and M_PAD as the TUNED entry, twice
    # the splits, so it would need 655360 fp32 of a 327680-float buffer.
    oversize = ("splitk", 32, 256, 4, 4, 3, 64)
    assert not wide._splitk_fits(2560, oversize)
    scale = torch.zeros(2560, dtype=torch.float32)
    x = types.SimpleNamespace(shape=(64, 6144), device=torch.device("cpu"))
    w = types.SimpleNamespace(shape=(2560, 6144))
    before = dict(wide._WS)
    message = _refused(wide, x, w, scale, oversize)
    assert "655360" in message and "327680" in message, message
    # Past the row budget is refused the same way, assertions or no assertions.
    _refused(wide, x, w, scale, ("splitk", 32, 256, 2, 4, 3, 32))
    # A refused launch allocated nothing: the fit check runs before the scratch is
    # taken, so the workspace is exactly what it was, whether or not some other call
    # has prealloc'd it yet.
    assert _same_ws(wide, before), wide._WS
    # And the plan the table does select still passes the same check.
    assert wide._splitk_fits(2560, wide.TUNED[(2560, 6144, 64)])


def check_the_bound_binds_a_numeric_family_tag_too(env):
    """The launcher's guard is the tile settings, not the tag in front of them.

    ``w8a16_gemv_wide`` routes every non-tile family to the split-K launcher and
    discards the first field of the cfg, and the registered PDL unit test hands it
    ``WIDE_CFG = (0, 32, 128, 8, 4, 3, 16)``: the legacy numeric tag, seven fields, an
    ordinary split-K launch. Measuring a cfg by its tag alone would let any of them
    through, so tagged ``"splitk"`` or not, the same oversize settings are refused with
    the same number in the message and the same in-bounds settings still reach the
    scratch -- which is where that unit test wants to arrive.
    """
    wide = env.wide
    import torch

    x = types.SimpleNamespace(shape=(64, 6144), device=torch.device("cpu"))
    w = types.SimpleNamespace(shape=(2592, 6144))
    w2560 = types.SimpleNamespace(shape=(2560, 6144))
    scale = torch.zeros(2592, dtype=torch.float32)
    # One N block past the TUNED shape on the TUNED tile settings: 81 x 2 x 64 x 32.
    assert wide._splitk_need(2592, 32, 2, 64) == 331776
    for cfg in ((0, 32, 256, 2, 4, 3, 64), ("splitk", 32, 256, 2, 4, 3, 64)):
        assert not wide._splitk_fits(2592, cfg), cfg
        message = _refused(wide, x, w, scale, cfg)
        assert "331776" in message and "327680" in message, (cfg, message)

    class Reached(Exception):
        pass

    def reaches_scratch(_device, _slot):
        raise Reached

    x.shape = (16, 6144)  # the row budget of the unit test's cfg
    scratch, wide._scratch = wide._scratch, reaches_scratch
    try:
        # 80 N blocks x 8 splits x 16 rows x 32 wide: exactly the buffer it asks for.
        assert wide._splitk_need(2560, 32, 8, 16) == EXPECTED_FLOATS
        for cfg in ((0, 32, 128, 8, 4, 3, 16), ("splitk", 32, 128, 8, 4, 3, 16)):
            assert wide._splitk_fits(2560, cfg), cfg
            try:
                wide._launch_splitk(x, w2560, None, None, cfg)
            except Reached:
                pass
            else:
                raise AssertionError(
                    f"an in-bounds cfg never reached the scratch: {cfg}"
                )
    finally:
        wide._scratch = scratch


def check_both_slots_are_sized_and_independent(env):
    import torch

    gemv, wide = env.gemv, env.wide

    device = torch.device("cpu")
    wide.prealloc(device)
    slots = list(range(gemv._N_SLOTS))
    assert slots == [0, 1] and sorted(key[1] for key in wide._WS) == slots, wide._WS
    arrays = []
    for slot in slots:
        ws, cnt = wide._WS[(device, slot)]
        assert ws.dtype is torch.float32 and ws.numel() == EXPECTED_FLOATS, ws
        assert ws.element_size() == 4 and ws.numel() * 4 == EXPECTED_BYTES
        assert cnt.dtype is torch.int32 and cnt.numel() == wide._WS_COUNTERS
        assert not ws.is_cuda and ws.is_contiguous()
        arrays.append((ws.data_ptr(), cnt.data_ptr()))
    assert len({ptr for ptr, _ in arrays}) == 2, "the two slots share one buffer"
    assert len({ptr for _, ptr in arrays}) == 2, "the two slots share one counter array"
    # Repeated calls hand back the same buffers, so a graph replay reads what capture
    # recorded.
    wide.prealloc(device)
    again = [wide._WS[(device, slot)] for slot in slots]
    assert [(ws.data_ptr(), cnt.data_ptr()) for ws, cnt in again] == arrays


def main():
    gemv, wide = _load_modules()
    env = SimpleNamespace(gemv=gemv, wide=wide)
    checks = [
        (name, value)
        for name, value in sorted(globals().items())
        if name.startswith("check_") and callable(value)
    ]
    for name, check in checks:
        check(env)
        print(f"ok  {name}")
    print(
        f"{len(checks)} checks passed (python {'-O' if sys.flags.optimize else 'default'})"
    )


if __name__ == "__main__":
    main()
