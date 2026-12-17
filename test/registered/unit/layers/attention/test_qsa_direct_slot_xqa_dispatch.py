"""CPU regressions for the private direct-slot XQA dispatch (SGLANG_PENNY_QSA_DIRECT).

``QwenSparseAttnBackend._forward_trtllm_sparse`` normally counts each row's valid
selections, compacts those slots into a page-aligned packed K/V temporary, and
hands the result to FlashInfer's paged decode. The direct path instead resolves
the selections into a table of physical pool slots and lets a privately built
XQA read the FP8 pool through it, so the temporary and the count kernel are both
off the launch. What that trades away is the paged decode's generality: the
pinned kernel is one FP8 E4M3 build at one geometry, so the dispatch has to
refuse everything the screen did not qualify. This file pins the refusal list and
the scratch/launch contract, because every wrong answer here is a silent
wrong-number path, a build inside a CUDA-graph capture, or a launch handed tables
of the wrong shape -- not an error:

* only the switch brings the module in, and it is read per forward; the build is
  deferred to the first qualified forward, so a switch that is merely set (a
  draft-only run, TP2, C1/C2) imports a module and builds no kernel;
* only a real TARGET_VERIFY batch at the fixed-W4 width goes direct -- 4 draft
  tokens, ``speculative_eagle_topk=1``, exactly 4 query rows per request -- so
  ordinary decode, draft-extend, a tree, an adaptive W8 verify (8 rows per
  request) and C1/C2 all keep the stock launch;
* no upper bound on the request count, so C3 through C16 and beyond are direct;
* the TP1 Flash-Next geometry itself (24 Q heads = 2 KV heads x 12, head dim 256,
  FP8 E4M3 pool, BF16 query) is required, which is what leaves TP2 -- 1 KV head,
  12 Q heads -- on the stock path without a separate rank check;
* the resolve pass and the launch are handed the original pool and tables sized
  to the CURRENT row count, both through a descending capture sequence (the
  runtime captures batches in descending order) and across a growth;
* the tables a capture baked an address into stay alive after a bigger eager
  batch replaces the live pair, because the backend -- not the caller that was
  handed a view -- holds the backing allocation.
"""

import gc
import weakref
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa
from sglang.srt.layers.attention.qsa import slot_xqa
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

# The served recipe's selection width (qsa/kernel.py: 2048 frozen blocks plus the
# drafted tail); a slot row is MAX_SEQ_LEN == 2112 wide, so it covers this with
# -1 padding.
INDEX_WIDTH = 2051
POOL_ROWS = 8
SCALE = 0.0625  # 1 / sqrt(256) == layer.scaling at this head dim
FP8 = torch.float8_e4m3fn
CPU = torch.device("cpu")
SLOT_ROW = (slot_xqa.MAX_SEQ_LEN,)
# Region identity, not the size, is what these cases check; the 128 MiB region is
# pinned by test_qsa_trtllm_scratch_share.py.
TEST_WORKSPACE_BYTES = 4096
# A verify window is W4 == 4 query rows per request, so concurrency C is C rows.
W4 = 4
DIRECT_C = (3, 4, 5, 6, 8, 16)
STOCK_C = (1, 2)
# The runtime captures its batch sizes in descending order.
DESCENDING_C = (6, 5, 4, 3)


def _mode(target_verify):
    """A forward mode view. The gate asks exactly one question of it."""
    return SimpleNamespace(
        is_target_verify=lambda: bool(target_verify),
        is_decode=lambda: not target_verify,
        is_draft_extend_v2=lambda: False,
    )


def _call(
    rows,
    batch=None,
    *,
    target_verify=True,
    draft_token_num=W4,
    topk=1,
    spec_info=True,
    width=INDEX_WIDTH,
    expanded_req_rows=True,
    kv_heads=slot_xqa.NUM_KV_HEADS,
    pool_dtype=FP8,
    query_dtype=torch.bfloat16,
    strided_q=False,
    in_graph=False,
):
    """A target-verify-shaped call site at the geometry the kernel is built for.

    ``batch=None`` keeps the honest W4 ratio (``rows // 4`` requests); anything
    else decouples the two, which is how a DP-padded row count is simulated.
    """
    batch = rows // W4 if batch is None else batch
    q = torch.zeros(
        rows, kv_heads * slot_xqa.GROUP_SIZE, slot_xqa.HEAD_DIM, dtype=query_dtype
    )
    if strided_q:
        q = q.permute(1, 0, 2).contiguous().permute(1, 0, 2)
    k = torch.zeros(POOL_ROWS, kv_heads, slot_xqa.HEAD_DIM, dtype=pool_dtype)
    return (
        SimpleNamespace(
            batch_size=batch,
            forward_mode=_mode(target_verify),
            spec_info=(
                None
                if not spec_info
                else SimpleNamespace(draft_token_num=draft_token_num, topk=topk)
            ),
            req_pool_indices=torch.arange(max(batch, 1), dtype=torch.int64),
        ),
        SimpleNamespace(
            sequence_lengths=torch.arange(1, rows + 1, dtype=torch.int32),
            row_req_pool_indices=(
                torch.arange(rows, dtype=torch.int32) % max(batch, 1)
                if expanded_req_rows
                else None
            ),
            is_cuda_graph=in_graph,
            fa2_valid_counts=torch.zeros(rows, dtype=torch.int32) if in_graph else None,
        ),
        q,
        k,
        k.clone(),
        torch.full((rows, width), -1, dtype=torch.int32),
    )


def _qualified(rows, **kw):
    forward_batch, metadata, q, k, v, indices = _call(rows, **kw)
    return qsa._penny_direct_slot_qualified(
        slot_xqa, forward_batch, metadata, q, k, v, indices
    )


def _direct_env(monkeypatch, *, built=True, capturing=False):
    """Switch on at test scale, with the packed-prep packs recorded, not forbidden."""
    monkeypatch.setattr(qsa, "_TRTLLM_WORKSPACE_BYTES", TEST_WORKSPACE_BYTES)
    monkeypatch.setattr(qsa, "_TRTLLM_SHARED_WORKSPACES", {})
    # The switch's own read is pinned by its own case below.
    monkeypatch.setattr(qsa, "_penny_direct_slot_xqa", lambda: slot_xqa)
    monkeypatch.setattr(qsa, "_trtllm_scratch_is_capturing", lambda device: capturing)

    seen = []

    def pack(*args, **kwargs):
        seen.append({"pack": None})

    monkeypatch.setattr(qsa, "qwen_sparse_valid_counts_triton", pack)
    monkeypatch.setattr(qsa, "qwen_sparse_kv_extraction_compact_triton", pack)
    state = {"built": built}

    def build(*args, **kwargs):
        # Faithful to the real memo: every qualified forward may call build(), and
        # only the first one does the work (hash + nvcc + dlopen).
        first = not state["built"]
        state["built"] = True
        if first:
            seen.append({"build": None})
        return "module"

    monkeypatch.setattr(slot_xqa, "is_built", lambda: state["built"])
    monkeypatch.setattr(slot_xqa, "build", build)

    def resolve(req_to_token, req_rows, indices, seq_lens, slots, counts, pool_rows):
        # resolve()'s own contract, restated so a wrong shape fails here.
        assert slots.shape == (indices.shape[0],) + SLOT_ROW, (
            f"resolve was handed {tuple(slots.shape)} slot rows for a "
            f"{indices.shape[0]}-row call"
        )
        assert counts.shape == (indices.shape[0],)
        assert slots.dtype is torch.int32 and slots.is_contiguous()
        assert counts.dtype is torch.int32 and counts.is_contiguous()
        seen.append(
            {
                "resolve": (
                    req_to_token,
                    req_rows,
                    indices,
                    seq_lens,
                    slots,
                    counts,
                    pool_rows,
                )
            }
        )

    def run(module, q, k, v, slots, counts, out, workspace, scale):
        assert slots.shape == (q.shape[0],) + SLOT_ROW and counts.shape == (q.shape[0],)
        assert out.shape == q.shape
        seen.append({"run": (module, q, k, v, slots, counts, out, workspace, scale)})

    monkeypatch.setattr(slot_xqa, "resolve", resolve)
    monkeypatch.setattr(slot_xqa, "run", run)
    return seen


def _backend():
    """A target-verify backend with the tables the direct path reads."""
    req_to_token = torch.arange(64, dtype=torch.int32).reshape(4, 16)
    backend = qsa.QwenSparseAttnBackend(
        SimpleNamespace(
            device=CPU,
            server_args=SimpleNamespace(
                enable_pdmux=False, enable_two_batch_overlap=False
            ),
            token_to_kv_pool=SimpleNamespace(
                qsa_compressed_page_size=64, qsa_num_groups=1
            ),
            req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
            model_config=SimpleNamespace(
                context_len=4096,
                hf_text_config=SimpleNamespace(indexer_compress_ratio=4),
            ),
        )
    )
    return backend, req_to_token


def _no_fallback(**kwargs):
    raise AssertionError("a qualified direct call fell back to paged decode")


def _recording_decode(seen):
    """The paged-decode dispatch the stock path uses, reduced to its shape."""

    def decode(**kwargs):
        seen.append({"decode": kwargs})
        query = kwargs["query"]
        return torch.zeros(query.shape[0], query.shape[1], query.shape[2])

    return decode


def _dispatch(backend, seen, concurrency, decode=_no_fallback, **kw):
    """One verify forward through the real call site.

    Returns the row count, the call tensors and the resolve/run arguments, which
    only exist for a direct dispatch.
    """
    rows = concurrency * W4
    call = _call(rows, **kw)
    backend._forward_trtllm_sparse(
        *call[2:5],
        SimpleNamespace(layer_id=0, scaling=SCALE),
        call[0],
        call[1],
        call[5],
        decode,
    )
    return (
        rows,
        call,
        next((c["resolve"] for c in reversed(seen) if "resolve" in c), None),
        next((c["run"] for c in reversed(seen) if "run" in c), None),
    )


def test_the_served_w4_concurrencies_dispatch_and_c1_c2_do_not():
    for concurrency in STOCK_C:
        assert not _qualified(concurrency * W4, batch=concurrency), (
            f"C{concurrency} must stay on the paged-decode launch it is qualified on"
        )
    for concurrency in DIRECT_C + (33, 256):
        assert _qualified(concurrency * W4, batch=concurrency), (
            f"C{concurrency} is the served fixed-W4 shape: the direct path has no "
            "upper concurrency bound, so C8 and C16 must be direct like C3"
        )


def test_unrelated_shapes_keep_the_stock_launch():
    refused = {
        # Any mode but target verify -- ordinary decode and draft-extend alike
        # (the graph metadata refresh rewrites a verify batch to EXTEND, too).
        "not target verify": dict(target_verify=False),
        # A wider window than the fixed-W4 recipe: an adaptive W8 verify at C6 is
        # 6 requests x 8 rows, and its spec field says so.
        "adaptive W8 verify": dict(batch=3, draft_token_num=8),
        # Row counts that are not one fixed window per request: DP token padding.
        "rows are not 4 per request": dict(batch=8),
        "empty batch": dict(batch=0),
        # A tree: the row mapping and the slot rows would both be per-branch.
        "speculative_eagle_topk=2": dict(topk=2),
        "no spec info at all": dict(spec_info=False),
        # TP2 splits the pool to 1 KV head and the query to 12 Q heads.
        "TP2 head geometry": dict(kv_heads=1),
        # Not the cache the pinned kernel was built for.
        "BF16 KV pool": dict(pool_dtype=torch.bfloat16),
        "fp16 query": dict(query_dtype=torch.float16),
        # A selection too wide for a slot row cannot be resolved into one.
        "index row wider than a slot row": dict(width=slot_xqa.MAX_SEQ_LEN + 1),
        # Request ids never expanded to one entry per query row: the slot rows
        # would be 4 requests wide, not 4 rows.
        "unexpanded row_req_pool_indices": dict(expanded_req_rows=False),
        "strided query rows": dict(strided_q=True),
    }
    for label, kw in refused.items():
        assert not _qualified(24, **kw), f"{label} must not take the direct path"


def test_the_switch_imports_the_module_but_the_build_waits_for_a_qualified_call(
    monkeypatch,
):
    from sglang.srt import utils as sglang_utils

    load = qsa._load_penny_direct_slot_xqa
    load.cache_clear()
    builds = []
    monkeypatch.setattr(sglang_utils, "is_sm120", lambda: True)
    monkeypatch.setattr(slot_xqa, "is_built", lambda: False)
    monkeypatch.setattr(
        slot_xqa, "build", lambda *a, **k: builds.append(1) or "module"
    )
    try:
        monkeypatch.delenv("SGLANG_PENNY_QSA_DIRECT", raising=False)
        assert qsa._penny_direct_slot_xqa() is None
        assert qsa._penny_direct_slot_xqa() is None
        assert builds == [], "a run with the switch off built the direct-slot module"

        monkeypatch.setenv("SGLANG_PENNY_QSA_DIRECT", "1")
        assert qsa._penny_direct_slot_xqa() is slot_xqa
        assert qsa._penny_direct_slot_xqa() is slot_xqa
        assert builds == [], (
            "the switch alone built a pinned JIT kernel: an unrelated run (draft "
            "only, TP2, C1/C2) must pay an import, not a build"
        )
        monkeypatch.setenv("SGLANG_PENNY_QSA_DIRECT", "0")
        assert qsa._penny_direct_slot_xqa() is None, (
            "the switch must be read per forward, not frozen into the import cache"
        )
        monkeypatch.setenv("SGLANG_PENNY_QSA_DIRECT", "1")

        seen = _direct_env(monkeypatch, built=False)
        backend, _req_to_token = _backend()
        for concurrency in STOCK_C:  # C1 and C2: qualified device, wrong window
            _dispatch(backend, seen, concurrency, _recording_decode(seen))
        assert not any("build" in c for c in seen), "C1/C2 built the kernel"

        seen.clear()
        _dispatch(  # TP2 geometry at the right width: still no build
            backend, seen, 24, _recording_decode(seen), kv_heads=1
        )
        assert not any("build" in c for c in seen), "a TP2 verify built the kernel"

        seen.clear()
        _dispatch(backend, seen, 6)
        _dispatch(backend, seen, 5)
        assert sum("build" in c for c in seen) == 1, (
            "the qualified warmup did not build exactly once, or every later "
            "qualified forward rebuilt and re-hashed the pinned source"
        )
    finally:
        load.cache_clear()


def test_a_first_build_inside_a_capture_is_a_refusal_not_a_built_kernel(monkeypatch):
    seen = _direct_env(monkeypatch, built=False, capturing=True)
    backend, _req_to_token = _backend()
    try:
        _dispatch(backend, seen, 6)
    except RuntimeError as exc:
        assert "capture" in str(exc)
    else:
        raise AssertionError("a first build inside a capture was allowed")
    assert seen == [], "the refusal happened after the build or after scratch was taken"
    assert backend._direct_slot_scratch == {}, (
        "a refused first build left capture-pool scratch behind"
    )
    assert backend._direct_slot_logged == set(), (
        "a refused first build logged dispatch evidence it did not produce"
    )


def test_the_direct_launch_replaces_the_count_and_compact_packs(monkeypatch):
    seen = _direct_env(monkeypatch)
    backend, req_to_token = _backend()

    # C1/C2 keep the launch they are qualified on, packs and all: the count and
    # compact prep runs, paged decode is called, and no slot table is written.
    for concurrency in STOCK_C:
        seen.clear()
        _dispatch(backend, seen, concurrency, _recording_decode(seen))
        assert [next(iter(c)) for c in seen] == ["pack", "pack", "decode"]
        assert not any("resolve" in c or "run" in c for c in seen)
        assert backend._fa2_scratch, "the stock path stopped allocating packed K/V"
    seen.clear()
    backend._fa2_scratch.clear()

    for concurrency in DIRECT_C:
        rows, call, resolve, launch = _dispatch(backend, seen, concurrency)
        assert not any("pack" in c or "decode" in c for c in seen), (
            "a qualified verify still ran the count kernel, the compact gather or "
            "paged decode"
        )
        assert launch[0] == "module"
        assert launch[8] == SCALE, "the direct launch moved the softmax scale"
        assert (
            backend._trtllm_workspace is launch[7]
        ), "the direct launch took a workspace of its own"
        assert resolve[0] is req_to_token, (
            "the resolve pass was handed a copy instead of the pool's own table"
        )
        assert resolve[2].dtype is torch.int32 and resolve[2].is_contiguous()
        assert resolve[1].shape == resolve[3].shape == (rows,), (
            "the resolve pass needs the expanded per-row request ids and lengths"
        )
        assert resolve[6] == POOL_ROWS
        assert torch.equal(resolve[3], call[1].sequence_lengths)
        assert resolve[4].shape == (rows,) + SLOT_ROW
        assert resolve[5].shape == (rows,)
        assert torch.equal(resolve[4], launch[4]), (
            "the launch reads slot rows other than the ones resolve wrote"
        )
        assert backend._fa2_scratch == {}, (
            "the direct path allocated packed K/V scratch"
        )

    # One line of dispatch evidence per shape, and a graph capture is its own
    # shape: a repeated eager call must not log again.
    assert len(backend._direct_slot_logged) == len(DIRECT_C)
    _dispatch(backend, seen, DIRECT_C[0])
    _dispatch(backend, seen, DIRECT_C[0], in_graph=True)
    assert len(backend._direct_slot_logged) == len(DIRECT_C) + 1
    assert sum("resolve" in call for call in seen) == len(DIRECT_C) + 2, (
        "a qualified verify forward did not resolve its slots"
    )


def test_descending_capture_shapes_get_their_own_table_rows(monkeypatch):
    """The runtime captures C16 down to C1, so a smaller call must shrink the views.

    The backing pair stays at the high-water row count (resolve wants the exact
    current row count, so handing it the grown allocation is a ValueError, and
    handing the launch a longer table than the batch would read padding as data).
    """
    seen = _direct_env(monkeypatch)
    backend, _req_to_token = _backend()

    for concurrency in DESCENDING_C:
        rows = concurrency * W4
        _dispatch(backend, seen, concurrency, in_graph=True)
        slots, counts = seen[-2]["resolve"][4], seen[-2]["resolve"][5]
        assert slots.shape == (rows,) + SLOT_ROW
        assert counts.shape == (rows,)
        # One allocation for the whole descending sequence: the first (largest)
        # shape backs every smaller one.
        assert len(backend._direct_slot_graph_scratch) == 1, (
            "a shrinking capture reallocated the tables instead of reusing the "
            "high-water backing pair"
        )

    # A larger eager call then grows the live pair ...
    _dispatch(backend, seen, 16)
    grown = seen[-2]["resolve"][4]
    assert grown.shape == (64,) + SLOT_ROW
    assert [b[0].shape[0] for b in backend._direct_slot_scratch.values()] == [64]
    # ... and a smaller call after it is served by views of the new backing.
    _dispatch(backend, seen, 3)
    shrunk = seen[-2]["resolve"][4]
    assert shrunk.shape == (12,) + SLOT_ROW
    assert shrunk.data_ptr() == grown.data_ptr(), (
        "a smaller call reallocated instead of viewing the high-water tables"
    )
    # Every captured graph keeps its own backing allocation.
    _dispatch(backend, seen, 8, in_graph=True)
    assert len(backend._direct_slot_graph_scratch) == 2


def test_captured_slot_tables_outlive_the_bigger_eager_batch(monkeypatch):
    """The retention rule the packed-K pair already follows, for the new tables."""
    seen = _direct_env(monkeypatch)
    backend, _req_to_token = _backend()

    _dispatch(backend, seen, 6, in_graph=True)
    captured_ptr = seen[-2]["resolve"][4].data_ptr()
    retained = backend._direct_slot_graph_scratch[captured_ptr]
    assert retained[0].shape == (24,) + SLOT_ROW and retained[1].shape == (24,), (
        "retention must hold the full backing allocation, not the view a capture "
        "was handed"
    )
    alive = weakref.ref(retained[0])
    alive_counts = weakref.ref(retained[1])
    del retained
    seen.clear()  # drop every reference the recorders took to the captured views
    gc.collect()
    assert alive() is not None and alive_counts() is not None, (
        "only the caller's view was keeping the captured tables alive"
    )

    _dispatch(backend, seen, 16)
    gc.collect()
    assert alive() is not None and alive().data_ptr() == captured_ptr, (
        "the slot tables a capture baked an address into were freed by the eager "
        "call that replaced the live pair"
    )
    assert seen[-2]["resolve"][4].data_ptr() != captured_ptr
    assert backend._direct_slot_graph_scratch[captured_ptr][0] is alive()
