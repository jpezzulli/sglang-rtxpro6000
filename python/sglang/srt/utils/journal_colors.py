"""Presentation-only ANSI colors for the default Python stderr log stream.

Under the Rust-backed Penny runtime the Rust layer already colors its HTTP
lines; this makes the Python scheduler readable in ``journalctl -u llmbrain``
too. Output-side only: no LogRecord is mutated, every emitted byte survives
(SGR sequences are the only addition, so stripping SGR restores the original
line exactly), and it engages solely when the runtime opted in
(``SGLANG_RUST_SERVER``), stderr really is the journald stream or a TTY, and
``NO_COLOR`` is unset. Custom logging configs never reach this formatter.
"""

from __future__ import annotations

import logging
import os
import re
import sys

# Stripping these restores the original journal text byte for byte.
SGR_RE = re.compile(r"\x1b\[[0-9;]*m")

_RESET = "\x1b[0m"
_CYAN = "\x1b[36m"
_GREEN = "\x1b[32m"
_YELLOW = "\x1b[33m"
_RED = "\x1b[31m"

# Matched at the start of the message so only batch labels get a label color.
# The literal "Prefill batch," / "Decode batch," stays contiguous between the
# wrapping SGR codes so grep still finds it; the optional " [123]" appears
# when SGLANG_LOG_FORWARD_ITERS is on.
_BATCH_LABEL = re.compile(r"^(Prefill batch|Decode batch)((?: \[\d+\])?,)")
# KV usage field only: requires a ", " field separator (never a bare line
# start) and the exact "token usage:" key, so mamba/swa/gpu/cpu usage,
# "#full token:" and counts are left alone. The number itself is kept
# verbatim inside the colored span.
_KV_USAGE = re.compile(r"(?<=, )(?:full )?token usage: [0-9.]+")
# Input/gen throughput fields, colored in the batch's own color (cyan on
# prefill, green on decode): the whole "... throughput (token/s): <num>" run
# is one contiguous span so the raw label stays greppable, and the match ends
# at the number so the ", " separator and any following field or optional
# suffix (queue count, est. TFLOPS/s, fwd occupancy) stay plain.
_THROUGHPUT = re.compile(r"(?<=, )(?:input|gen) throughput \(token/s\): [0-9.]+")


def _color_message(message: str, levelno: int) -> str:
    if levelno >= logging.ERROR:
        # journald splits writes at newlines, so every line carries its own
        # scoped red ... reset pair (multiline tracebacks included).
        return "\n".join(_RED + line + _RESET for line in message.split("\n"))
    label = _BATCH_LABEL.match(message)
    if not label:
        # Only scheduler batch lines get field colors; no blanket yellow.
        return message
    color = _CYAN if label[1] == "Prefill batch" else _GREEN
    message = color + label[1] + label[2] + _RESET + message[label.end() :]
    message = _KV_USAGE.sub(lambda m: _YELLOW + m[0] + _RESET, message)
    return _THROUGHPUT.sub(lambda m: color + m[0] + _RESET, message)


class JournalColorFormatter(logging.Formatter):
    """Default formatter pass-through that colors only the message part."""

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        # The default format is "[<asctime><prefix>] <message>"; the first
        # "] " closes the (space-, digit- and bracket-only) prefix so the
        # timestamp stays plain.
        sep = text.find("] ")
        if sep == -1:
            return _color_message(text, record.levelno)
        return text[: sep + 2] + _color_message(text[sep + 2 :], record.levelno)


def journal_or_tty(environ: dict, is_tty: bool, stat_result) -> bool:
    """True when stderr is a real journald stream (JOURNAL_STREAM matches the
    fstat'd device:inode) or an interactive TTY."""
    if is_tty:
        return True
    expected = environ.get("JOURNAL_STREAM", "")
    return bool(expected) and expected == f"{stat_result.st_dev}:{stat_result.st_ino}"


def maybe_colorize_handlers(handlers, fmt: str, datefmt: str) -> None:
    """Swap in the colored formatter on logging's default stderr handler."""
    if os.environ.get("NO_COLOR"):
        return
    try:
        is_tty = os.isatty(2)
        stderr_stat = os.fstat(2)
    except OSError:
        return
    if not journal_or_tty(os.environ, is_tty, stderr_stat):
        return
    for handler in handlers:
        if isinstance(handler, logging.StreamHandler) and handler.stream is sys.stderr:
            handler.setFormatter(JournalColorFormatter(fmt, datefmt=datefmt))
