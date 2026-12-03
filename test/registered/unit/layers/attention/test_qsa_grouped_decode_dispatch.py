"""Grouped QSA decode-MQA dispatch (donor lever A0: four verify rows per group).

Only the eligibility derivation runs here; the kernel is GPU-only and its parity
against the per-row scorer is screened separately at the served W4 verify shape.
This file pins that contract, because a wrong answer is not an error but silently
scoring a request against another request's compressed pages: four rows may share
one tile only when they are provably one request's whole target-verify window.
"""

from types import SimpleNamespace

from sglang.srt.layers.attention.qsa.mqa import grouped_decode_rows
from sglang.srt.layers.attention.qsa.qsa_indexer import _grouped_verify_rows
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _batch(draft_token_num, topk=1, ragged=None, with_spec_info=True):
    """A target-verify forward batch view: only spec_info is consulted."""
    spec_info = (
        None
        if not with_spec_info
        else SimpleNamespace(
            draft_token_num=draft_token_num, topk=topk, ragged_verify_layout=ragged
        )
    )
    return SimpleNamespace(spec_info=spec_info)


def test_grouped_verify_rows_accept_the_served_c6_w4_window_only(monkeypatch):
    monkeypatch.setenv("QWEN_A_MQA_DEC_GRP", "1")
    # The screened shape: C6 x W4 target verify = 6 requests x 4 rows = 24 rows,
    # and no #46631-style 64-total-row floor hides that concurrency behind the
    # per-row fallback.
    assert _grouped_verify_rows(True, _batch(4), 24) == 4
    assert grouped_decode_rows(24, 8, 4, 4) == 4

    # Everything else keeps the per-row scorer: a wider window (W8 verify), a
    # narrower one, a tree, ragged per-request verify lengths, no spec input, a
    # row count that is not whole groups (DP token padding), and any mode that
    # is not target verify (ordinary decode and draft-extend alike).
    assert _grouped_verify_rows(True, _batch(8), 48) == 1
    assert _grouped_verify_rows(True, _batch(2), 12) == 1
    assert _grouped_verify_rows(True, _batch(4, topk=2), 24) == 1
    assert _grouped_verify_rows(True, _batch(4, ragged=object()), 24) == 1
    assert _grouped_verify_rows(True, _batch(4, with_spec_info=False), 24) == 1
    assert _grouped_verify_rows(True, _batch(4), 26) == 1
    assert _grouped_verify_rows(True, _batch(4), 0) == 1
    assert _grouped_verify_rows(False, _batch(4), 24) == 1

    # The kernel-side gate is independent of the caller's claim: it also refuses
    # index-head counts the tile cannot pack (too few real heads to fill the
    # MMA's N multiple, or a different indexer width than the four the grouped
    # tile was validated against) and the whole lever when it is off.
    assert grouped_decode_rows(24, 2, 4, 4) == 1
    assert grouped_decode_rows(24, 8, 8, 4) == 1
    assert grouped_decode_rows(24, 8, 4, 1) == 1
    assert grouped_decode_rows(25, 8, 4, 4) == 1
    monkeypatch.delenv("QWEN_A_MQA_DEC_GRP")
    assert grouped_decode_rows(24, 8, 4, 4) == 1


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
