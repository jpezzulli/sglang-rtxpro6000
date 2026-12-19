"""Focused CPU tests for the journal-only scheduler log colors (journal_colors)."""

import importlib.util
import logging
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

REPO = Path(__file__).resolve().parents[4]


def _load(name, relpath):
    # Load stdlib-only modules straight from file so this stays a light CPU
    # test (no torch/psutil chain through the sglang.srt package __init__).
    spec = importlib.util.spec_from_file_location(name, REPO / relpath)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


jc = _load("journal_colors", "python/sglang/srt/utils/journal_colors.py")
log_parser = _load("journal_log_parser", "python/sglang/srt/debug_utils/log_parser.py")

FMT = "[%(asctime)s] %(message)s"
DATEFMT = "%Y-%m-%d %H:%M:%S"
PLAIN = logging.Formatter(FMT, DATEFMT)
CREATED = time.mktime(time.strptime("2026-12-18 10:59:24", "%Y-%m-%d %H:%M:%S"))

PREFILL = (
    "Prefill batch, #new-seq: 1, #new-token: 64, #cached-token: 0, "
    "full token usage: 0.00, mamba usage: 0.08, #running-req: 0, "
    "#queue-req: 0, #pending-token: 0, cuda graph: False, "
    "input throughput (token/s): 16008.33"
)
DECODE = (
    "Decode batch, #running-req: 1, #full token: 0, full token usage: 0.00, "
    "mamba num: 0, mamba usage: 0.00, accept len: 3.10, accept rate: 0.70, "
    "cuda graph: True, gen throughput (token/s): 0.29, #queue-req: 0"
)
LEGACY = (
    "Decode batch, #running-req: 1, #token: 512, token usage: 0.25, "
    "gen throughput (token/s): 2.35, #queue-req: 0,"
)
TRACEBACK = (
    "Scheduler hit an exception: ValueError: boom\n"
    "Traceback (most recent call last):\n"
    "  at scheduler.py\n"
    "ValueError: boom"
)


def _record(msg, level=logging.INFO):
    rec = logging.LogRecord(
        "scheduler", level, Path(__file__).as_posix(), 0, msg, None, None
    )
    rec.created = CREATED  # fixed timestamp: plain vs colored compare exactly
    return rec


def _format_both(msg, level=logging.INFO):
    rec = _record(msg, level)
    return PLAIN.format(rec), jc.JournalColorFormatter(FMT, DATEFMT).format(rec)


def test_stripping_only_sgr_restores_original_bytes():
    for msg, level in [
        (PREFILL, logging.INFO),
        (DECODE, logging.INFO),
        (LEGACY, logging.INFO),
        (TRACEBACK, logging.ERROR),
        (TRACEBACK, logging.CRITICAL),
        ("plain warning", logging.WARNING),
    ]:
        plain, colored = _format_both(msg, level)
        assert jc.SGR_RE.sub("", colored) == plain


def test_timestamp_prefix_untouched():
    plain, colored = _format_both(PREFILL)
    assert plain.startswith("[2026-12-18 10:59:24] ")  # fixed record time
    assert colored.startswith("[2026-12-18 10:59:24] \x1b")
    head = plain[: plain.find("] ") + 2]
    assert "\x1b" not in head


def test_prefill_label_and_throughput_cyan_fields_intact():
    _, colored = _format_both(PREFILL)
    assert "\x1b[36mPrefill batch,\x1b[0m" in colored  # literal stays greppable
    assert "\x1b[33mfull token usage: 0.00\x1b[0m" in colored
    # The whole input-throughput field (label, unit, colon, space, number) is
    # one cyan span that resets right after the number (it is the last field).
    assert "\x1b[36minput throughput (token/s): 16008.33\x1b[0m" in colored
    assert colored.endswith("\x1b[36minput throughput (token/s): 16008.33\x1b[0m")
    for plain_field in (
        ", mamba usage: 0.08,",
        "#new-token: 64, #cached-token: 0,",
        "#running-req: 0, #queue-req: 0, #pending-token: 0,",
    ):
        assert plain_field in colored


def test_decode_label_and_throughput_green_fields_intact():
    _, colored = _format_both(DECODE)
    assert "\x1b[32mDecode batch,\x1b[0m" in colored
    assert "\x1b[33mfull token usage: 0.00\x1b[0m" in colored
    # The whole gen-throughput field is one green span, reset right after the
    # number: the ", " separator and the following "#queue-req" stay plain
    # (no bleed into the queue count or the trailing fields).
    assert "\x1b[32mgen throughput (token/s): 0.29\x1b[0m, #queue-req: 0" in colored
    assert "\x1b[32m#queue-req" not in colored
    for plain_field in (
        "mamba num: 0, mamba usage: 0.00,",
        "accept len: 3.10, accept rate: 0.70,",
    ):
        assert plain_field in colored


def test_throughput_resets_before_optional_trailing_metric():
    # Optional suffixes appended after the throughput number keep the colored
    # span limited to label..number and stay plain themselves.
    _, colored = _format_both(PREFILL + ", est. prefill TFLOPS/s (per GPU): 123.45")
    assert (
        "\x1b[36minput throughput (token/s): 16008.33\x1b[0m, est. prefill TFLOPS/s"
        in colored
    )

    _, colored = _format_both(
        DECODE.replace(
            "gen throughput (token/s): 0.29",
            "gen throughput (token/s): 0.29, est. read BW (GB/s per GPU): 40.00",
        )
    )
    assert "\x1b[32mgen throughput (token/s): 0.29\x1b[0m, est. read BW" in colored


def test_iter_suffix_and_plain_token_usage():
    _, colored = _format_both(PREFILL.replace("Prefill batch,", "Prefill batch [42],"))
    assert "\x1b[36mPrefill batch [42],\x1b[0m" in colored

    _, colored = _format_both(LEGACY)
    assert "\x1b[33mtoken usage: 0.25\x1b[0m" in colored
    assert "#token: 512," in colored  # counts stay plain

    # Non-KV "* token usage" keys (swa/gpu/cpu) are untouched.
    _, colored = _format_both(
        DECODE.replace("full token usage: 0.00", "swa token usage: 0.10")
    )
    assert ", swa token usage: 0.10," in colored
    assert "\x1b[32m" in colored  # label still green
    assert "\x1b[33m" not in colored  # no yellow on the non-KV key


def test_error_red_each_line_with_scoped_resets():
    plain, colored = _format_both(TRACEBACK, logging.ERROR)
    head_len = plain.index("] ") + 2
    body_lines = colored[head_len:].split("\n")
    assert all(
        line.startswith("\x1b[31m") and line.endswith("\x1b[0m") for line in body_lines
    ), "journal splits lines: every physical line must be self-contained"
    assert colored.count("\x1b[31m") == colored.count("\x1b[0m") == len(body_lines)
    # A journal line holding only the exception's last row is still red.
    assert "\x1b[31mValueError: boom\x1b[0m" in colored


def test_exc_info_traceback_also_red():
    try:
        raise ValueError("boom")
    except ValueError:
        rec = _record("Scheduler hit an exception", logging.ERROR)
        rec.exc_info = sys.exc_info()
    colored = jc.JournalColorFormatter(FMT, DATEFMT).format(rec)
    assert "\x1b[31mTraceback (most recent call last):\x1b[0m" in colored
    assert jc.SGR_RE.sub("", colored) == PLAIN.format(rec)


def test_other_info_lines_not_colored():
    for msg in (
        "The server is fired up and ready to roll!",
        "unrelated, token usage: 0.10",  # batch-label short-circuit
        "mamba usage: 0.5",
    ):
        _, colored = _format_both(msg)
        assert "\x1b" not in colored


def _journal_env(monkeypatch, *, match, no_color=False, is_tty=False):
    monkeypatch.delenv("NO_COLOR", raising=False)
    if no_color:
        monkeypatch.setenv("NO_COLOR", "1")
    st = os.fstat(2)
    monkeypatch.setenv(
        "JOURNAL_STREAM", f"{st.st_dev}:{st.st_ino}" if match else "8:4242"
    )
    monkeypatch.setattr(jc.os, "isatty", lambda fd: is_tty)


def test_gate_honors_no_color(monkeypatch):
    handler = logging.StreamHandler(sys.stderr)
    _journal_env(monkeypatch, match=True, no_color=True, is_tty=True)
    jc.maybe_colorize_handlers([handler], FMT, DATEFMT)
    assert not isinstance(handler.formatter, jc.JournalColorFormatter)


def test_gate_requires_journal_stream_or_tty(monkeypatch):
    handler = logging.StreamHandler(sys.stderr)
    _journal_env(monkeypatch, match=False)  # ordinary pipe: stays plain
    jc.maybe_colorize_handlers([handler], FMT, DATEFMT)
    assert not isinstance(handler.formatter, jc.JournalColorFormatter)

    _journal_env(monkeypatch, match=True)  # journald stderr
    jc.maybe_colorize_handlers([handler], FMT, DATEFMT)
    assert isinstance(handler.formatter, jc.JournalColorFormatter)

    handler_tty = logging.StreamHandler(sys.stderr)
    _journal_env(monkeypatch, match=False, is_tty=True)  # interactive TTY
    jc.maybe_colorize_handlers([handler_tty], FMT, DATEFMT)
    assert isinstance(handler_tty.formatter, jc.JournalColorFormatter)


def test_journal_or_tty_unit():
    st = SimpleNamespace(st_dev=8, st_ino=22312)
    assert jc.journal_or_tty({"JOURNAL_STREAM": "8:22312"}, False, st)
    assert jc.journal_or_tty({}, True, st)
    assert not jc.journal_or_tty({"JOURNAL_STREAM": "8:1"}, False, st)
    assert not jc.journal_or_tty({}, False, st)


def test_log_parser_survives_colored_input():
    pytest.importorskip("polars")
    plain, colored = _format_both(LEGACY)
    df_plain = log_parser.parse(plain)
    df_colored = log_parser.parse(colored)
    assert df_plain.equals(df_colored)
    assert df_plain["token_usage"][0] == 0.25
    assert df_plain["num_token"][0] == 512


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
