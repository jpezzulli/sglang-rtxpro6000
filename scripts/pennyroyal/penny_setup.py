#!/usr/bin/env python3
"""Optional interactive setup for Pennyroyal: ./configure-penny.

Stdlib-only terminal wizard. It produces exactly the same validated files as
the non-interactive path because it shares penny_config.py for the .env-style
format, validation, and command generation. Rerunning loads existing choices;
unrecognized advanced keys are preserved; cancelling, EOF, or a declined
confirmation writes nothing. Every save is a NEW timestamped settings file (and
for --container a new timestamped launch folder); a previous file is never
replaced, renamed, removed or backed up - the operator renames or moves what
they like and starts the printed command with the exact new outputs.

This utility only writes configuration, and for --container the ordinary
launch files those settings describe (see the generated run.sh contract in
scripts/pennyroyal/penny_config.py), then prints the next command. It does not
download models, install packages, start or restart anything, load a model,
delete caches, change ownership, run sudo, or touch the network.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional, TextIO

sys.path.insert(0, str(Path(__file__).resolve().parent))

import penny_config as pc  # noqa: E402


class Cancelled(Exception):
    """The user (or EOF) ended the session before the save confirmation."""


class Prompt:
    """Small stdin/stdout helper. Empty stdin (EOF) and 'q' always cancel."""

    def __init__(
        self,
        stdin: Optional[TextIO] = None,
        stdout: Optional[TextIO] = None,
        assume_yes: bool = False,
    ) -> None:
        self.stdin = stdin or sys.stdin
        self.stdout = stdout or sys.stdout
        self.assume_yes = assume_yes

    def say(self, text: str = "") -> None:
        print(text, file=self.stdout)

    def _read(self, label: str, keep_spaces: bool = False) -> str:
        self.stdout.write(label)
        self.stdout.flush()
        line = self.stdin.readline()
        if line == "":
            self.say("")
            raise Cancelled()
        line = line.rstrip("\n").rstrip("\r")
        answer = line if keep_spaces else line.strip()
        if answer.strip().lower() in {"q", "quit"}:
            raise Cancelled()
        return answer

    def ask(self, label: str, default: str = "", allow_empty: bool = False) -> str:
        suffix = f" [{default}]" if default else (" [optional]" if allow_empty else "")
        while True:
            answer = self._read(f"{label}{suffix}: ")
            if answer:
                return answer
            if default:
                return default
            if allow_empty:
                return ""
            self.say("  Enter a value, or 'q' to cancel without saving.")

    def ask_verbatim(self, label: str, default: str = "") -> str:
        """Ask one question and keep the answer's outer spaces.

        The two image preprocessing cache settings are the only users: a directory
        or a budget with padding is not the value that was written, and trimming it
        here would save a path the operator never typed.
        """
        suffix = f" [{default}]" if default else " [optional]"
        answer = self._read(f"{label}{suffix}: ", keep_spaces=True)
        return answer if answer or not default else default

    def ask_validated(
        self, label: str, spec: pc.KeySpec, default: str = "", allow_empty: bool = False
    ) -> str:
        # Re-ask on an invalid answer; EOF always raises Cancelled, so the loop
        # cannot trap a piped session.
        while True:
            answer = self.ask(label, default=default, allow_empty=allow_empty)
            try:
                return pc.validate_value(spec, answer, "your answer")
            except pc.ConfigError as exc:
                self.say(f"  {exc}")

    def choose(
        self,
        label: str,
        options: list[tuple[str, str]],
        default: str = "",
        accept: Optional[dict[str, str]] = None,
        manual: Optional[tuple[str, str]] = None,
    ) -> str:
        """Numbered menu, printed BEFORE the question.

        options are (value, display); manual is one more (value, display) the
        caller interprets as a free-text entry (it returns that value). Enter
        keeps the current/default value, 'q' or EOF cancels, a number or the
        choice's own text selects, and anything else is re-asked.
        """
        items = list(options) + ([manual] if manual else [])
        self.say(label + ":")
        for number, (_, display) in enumerate(items, start=1):
            self.say(f"  [{number}] {display}")
        keep = "Enter keeps the default"
        for number, (value, _) in enumerate(items, start=1):
            if value == default:
                keep = f"Enter keeps [{number}] {value}"
                break
        else:
            if default:
                keep = f"Enter keeps the current value ({default})"
        while True:
            answer = self._read(f"  Choice ({keep}, 'q' cancels): ").lower()
            if not answer:
                return default
            if answer.isdigit() and 1 <= int(answer) <= len(items):
                return items[int(answer) - 1][0]
            for value, _ in items:
                if answer == value.lower():
                    return value
            hit = (accept or {}).get(answer)
            if hit is not None:
                return hit
            self.say(
                "  Pick one of the listed numbers, or Enter for the "
                "default; 'q' cancels without saving."
            )

    def confirm(self, label: str, default: bool = True) -> bool:
        if self.assume_yes:
            return True
        answer = self.choose(
            label,
            [("yes", "yes"), ("no", "no")],
            default="yes" if default else "no",
            accept={word: "yes" for word in pc.TRUE_VALUES + ("y", "yes")}
            | {word: "no" for word in pc.FALSE_VALUES + ("n", "no")},
        )
        return answer == "yes"


# Prompt order for the wizard: basic section first, advanced on request.
# The keys a normal first run should not have to think about (the sglang and
# python programs, the image, the runtime identity, the NIXL prefix, the
# capacity and PLE knobs) are all advanced=True in penny_config.py, so they
# only appear when the operator says yes to the advanced section.
_BASIC_ORDER = (
    "REPO_ROOT",
    "VENV_PATH",
    "LAUNCH_DIR",
    "PENNYROYAL_IMAGE",
    "HOST_MODELS_ROOT",
    "TARGET_MODEL",
    "DRAFT_MODEL",
    "NIXL",
    "HOST_CACHE_BASE",
    "HOST_NIXL_STORAGE_BASE",
    "CACHE_BASE",
    "NIXL_STORAGE_BASE",
    "GPU",
    "NVIDIA_GPU",
    "PENNYROYAL_PORT",
    "SGLANG_HICACHE_NIXL_MAX_CACHE_GB",
    "PENNY_HICACHE_SIZE_GB",
)
_ADVANCED_ORDER = (
    "USER_ID",
    "GROUP_ID",
    "PENNY_PLE_BACKEND",
    "PENNY_PLE_NVME_MODEL",
    "SGLANG_HICACHE_TORCH_PINNED_ALLOC",
    "SGLANG_MM_PREPROCESS_DEVICE",
    pc.MM_CACHE_DIR_KEY,
    pc.MM_CACHE_SIZE_KEY,
    "SGLANG_FORWARD_UNKNOWN_TOOLS",
    pc.MTP_POLICY_KEY,
    "MAX_RUNNING_REQUESTS",
    "MAX_MAMBA_CACHE_SIZE",
    "MAX_TOTAL_TOKENS",
    pc.GRAFANA_LIVE_URL_KEY,
    pc.GRAFANA_LIVE_TOKEN_FILE_KEY,
    "TP_SIZE",
    "PENNY_BUILD_JOBS",
    "NIXL_PREFIX",
)
# Private kernel-path escape hatches: still validated, adopted, forwarded and
# re-saved verbatim (see the saved-key preservation pass below), but never
# asked about -- eligible Flash-Next SM120 launches choose the accepted paths
# automatically, so a normal setup has no kernel questions to answer.
_PRIVATE_KEYS = frozenset({"SGLANG_SM120_ONLINE_MXFP8"})
# Default-off settings whose blank answer is a real decision. Enter keeps what is
# already saved (that is what an empty answer means everywhere in this wizard), so
# `none` is the usable way back to off: it saves the explicit blank line that
# suppresses an inherited value instead of leaving the key unsaid.
_DEFAULT_OFF_KEYS = (
    pc.MM_CACHE_DIR_KEY,
    pc.MM_CACHE_SIZE_KEY,
    pc.GRAFANA_LIVE_URL_KEY,
    pc.GRAFANA_LIVE_TOKEN_FILE_KEY,
)
_CLEAR_ANSWERS = frozenset({"none", "off", "clear"})
_ALWAYS_REQUIRED = (
    "TARGET_MODEL",
    "DRAFT_MODEL",
    "REPO_ROOT",
    "VENV_PATH",
    "CACHE_BASE",
    "NIXL_STORAGE_BASE",
    "HOST_MODELS_ROOT",
    "HOST_CACHE_BASE",
    "HOST_NIXL_STORAGE_BASE",
    "LAUNCH_DIR",
)


# One short plain-English line per question, printed before it. The technical
# variable name stays in the review listing and in the saved file; the wizard
# asks about what the thing is for instead of its exported spelling.
_EXPLANATIONS = {
    "REPO_ROOT": "the folder you unpacked Pennyroyal into; a first run keeps "
    "the suggested path",
    "VENV_PATH": "the Python environment folder holding the sglang command; a "
    "first run keeps the suggested path",
    "SGLANG_EXE": "the sglang program itself, only worth changing when that "
    "folder layout is unusual",
    "PYTHON": "the python interpreter that starts the server, only worth "
    "changing for an unusual layout",
    "TARGET_MODEL": "the folder of the downloaded model you want to serve",
    "DRAFT_MODEL": "the smaller model the DFlash2 profiles draft tokens with",
    "LAUNCH_DIR": "the folder this setup writes your container files into: "
    "run.sh plus the config folder it mounts; save here, and "
    "afterwards ./run.sh runs those files with no Python, "
    "Compose or checkout involved",
    "PENNYROYAL_IMAGE": "which container image to start; change it only to pin "
    "a different published tag",
    "PENNYROYAL_PORT": "the port on this machine the API listens on",
    "NIXL": "the persistent disk cache tier (the NIXL FILE backend). on is the "
    "qualified default; off simply drops the disk tier: the GPU radix "
    "cache, the RAM cache, the model and the speculation settings all "
    "stay as they are, and nothing on disk is deleted. A 0 budget below "
    "is an uncapped cache, not this switch",
    "TP_SIZE": "how many GPUs one model is split across; blank keeps the "
    "profile's qualified TP1 (TP2 also needs both cards named in "
    "the device question below, e.g. 0,1)",
    "CACHE_BASE": "the folder for compiled kernels and runtime files. That is "
    "not the RAM model cache and nothing here deletes it",
    "NIXL_STORAGE_BASE": "the folder the persistent NIXL cache writes to on " "disk",
    "HOST_MODELS_ROOT": "the folder on this machine that the container sees as "
    "its read-only models folder",
    "HOST_CACHE_BASE": "the folder on this machine that the container uses for "
    "compiled kernels and runtime files",
    "HOST_NIXL_STORAGE_BASE": "the folder on this machine the container uses "
    "for its persistent NIXL cache on disk; not "
    "mounted, and not asked about again, when the "
    "disk tier is off",
    "GPU": "which physical graphics card the model gets; the menu lists what "
    "the machine reported, and a multi-rank launch names every "
    "card once in this one field (for example 0,1, in the "
    "order they should be used)",
    "NVIDIA_GPU": "which physical graphics card the container may use; naming "
    "several (0,1) reserves exactly those and no others",
    "SGLANG_MM_PREPROCESS_DEVICE": "where image and audio input is prepared; "
    "the CPU is the qualified default",
    pc.MM_CACHE_DIR_KEY: "the one folder the image preprocessing cache may "
    "share between the workers that prepare pictures; blank (the "
    "default) keeps today's launch, where each worker caches on its "
    "own and nothing is shared, and inside a container the path is "
    "the container's own (/cache/<name> or /dev/shm/<name>)",
    pc.MM_CACHE_SIZE_KEY: "how many MiB (1 MiB = 1024*1024 bytes) that "
    "preprocessing cache may hold on to; blank keeps the runtime's "
    "own default, 0 means no cache at all, and a shared folder needs "
    "a positive number here — changing the number means a fresh "
    "folder, because the folder keeps the number it was made with",
    "PENNY_HICACHE_SIZE_GB": "how much system RAM the KV cache's RAM tier may "
    "use, in decimal GB (1 GB = 1e9 bytes, not GiB). "
    "This is separate from the PLE embedding table, "
    "which has its own RAM or NVMe placement, and "
    "separate from the compiled cache folder above",
    "SGLANG_HICACHE_NIXL_MAX_CACHE_GB": "a cap in GiB on the persistent NIXL "
    "cache folder on disk. 0 means no cap: "
    "the NIXL cache stays enabled and is "
    "not turned off",
    "PENNY_PLE_BACKEND": "where the PLE embedding table lives (RAM by default, "
    "or a prepared NVMe snapshot); it is unrelated to the "
    "RAM cache size above",
    "PENNY_PLE_NVME_MODEL": "the prepared NVMe snapshot folder, when PLE lives "
    "on NVMe",
    "SGLANG_HICACHE_TORCH_PINNED_ALLOC": "allocate the RAM cache's host buffers "
    "as pinned host memory, the workaround "
    "for HiCache transfers under WSL2; "
    "leave it off on native Linux",
    "SGLANG_FORWARD_UNKNOWN_TOOLS": "pass tool names this build does not know "
    "through to the model",
    pc.MTP_POLICY_KEY: "how wide the native-MTP draft blocks are at each "
    "concurrency: tiered (block 8 at one request, 4 "
    "at two or more), adaptive (the v3.0.2 policy, "
    "which may move between the two at one request) "
    "or fixed-w4 (block 4 everywhere), each with the "
    "launch width that carries it. Enter saves "
    "nothing and leaves the choice to the recipe, "
    "which today means fixed-w4 on the single-GPU "
    "FR-Spec launch and tiered elsewhere; an image "
    "predating that keeps its tiered. A saved value "
    "outranks the shell like any other setting, and "
    "the DFlash2 profiles route their own widths and "
    "do not have the knob",
    "MAX_RUNNING_REQUESTS": "how many requests are admitted at once; leaving "
    "it blank uses the recipe default",
    "MAX_MAMBA_CACHE_SIZE": "how many recurrent-state slots are kept; blank "
    "uses the recipe default",
    "MAX_TOTAL_TOKENS": "an optional cap on the shared KV pool; blank lets the "
    "engine size it from the memory it profiles",
    "PENNY_BUILD_JOBS": "how many compile jobs the first start may run; blank "
    "uses the recipe default",
    "NIXL_PREFIX": "where NIXL is installed when that is outside the normal "
    "linker path",
    pc.GRAFANA_LIVE_URL_KEY: "where the server pushes its short-term Grafana "
    "Live frames; blank (the default) publishes nothing, and a destination "
    "with no where to put the credential is refused before the launch rather "
    "than at the first push. The path may carry a proxy prefix, and the "
    "credential itself never belongs in this answer (or in any other "
    "Pennyroyal file, or on a command line)",
    pc.GRAFANA_LIVE_TOKEN_FILE_KEY: "the file the runtime reads the "
    "Grafana-issued bearer token from -- the path, not the token, and the "
    "runtime reads it while this setup only carries the name. Inside a "
    "container it is the container's own path, which is where the operator's "
    "read-only secret mount puts it",
    "USER_ID": "the numeric user that owns the writable folders inside the "
    "container",
    "GROUP_ID": "the numeric group that owns those folders",
    "PENNYROYAL_PROFILE": "which model recipe the saved file runs; the "
    "maintained profiles are the native-MTP Flash-Next ones (FR-Spec on the "
    "default recipe, or without it) and new setups start there; 27b and the "
    "DFlash2 Flash-Next profile are deprecated as of 3.2 — still selectable, "
    "still keeping their own draft and routing settings, but no longer taking "
    "new tuning and their serving is not re-qualified",
}

# Installer plumbing that only matters when the shipped layout is not the one
# on this machine, so it waits for the advanced section instead of interrupting
# a first run.
_ADVANCED_NOTE = (
    "the paths of the sglang and python programs, the "
    "container image, the runtime user and group, the NIXL "
    "install prefix, and the first-start compile jobs, plus "
    "the optional Grafana Live push"
)


def _explain(prompt: Prompt, name: str, extra: str = "") -> None:
    """Print the human explanation of a question before asking it."""
    text = _EXPLANATIONS.get(name, "")
    if extra:
        text = f"{text} — {extra}" if text else extra
    if text:
        prompt.say(f"  {text}")


def ordered_names(mode: str, advanced: bool = False) -> list[str]:
    specs = pc.specs_for(mode)
    order = _ADVANCED_ORDER if advanced else _BASIC_ORDER
    names = [
        name
        for name in order
        if name in specs
        and bool(specs[name].advanced) == advanced
        and name not in _PRIVATE_KEYS
    ]
    names += [
        name
        for name in specs
        if name not in order
        and name not in _PRIVATE_KEYS
        and bool(specs[name].advanced) == advanced
    ]
    return names


# Sentinel choose() returns for its manual-entry row; the caller then asks
# free text. Values like these never collide with real settings.
_MANUAL = "__manual__"


def _ask_cuda_id(prompt: Prompt, spec: pc.KeySpec, default: str) -> str:
    """The 'another GPU' row: ask the LOGICAL CUDA index as a bare number.

    The saved value is still a cuda:N string, but typing 'cuda:N' invites the
    mistake this whole screen guards against: a host GPU index (what nvidia-smi
    lists) is not the CUDA id once CUDA_VISIBLE_DEVICES restricts the view, and
    this setup never maps one to the other. 'q'/EOF still cancels via _read.
    """
    shown = default.removeprefix("cuda:") if default.startswith("cuda:") else ""
    while True:
        answer = prompt.ask(
            "  logical CUDA index of that GPU (a number, e.g. 1 — NOT the "
            "host GPU index; this setup does not map between them)",
            default=shown,
        )
        text = answer.strip().lower()
        number = text[5:] if text.startswith("cuda:") else text
        try:
            return pc.validate_value(spec, f"cuda:{number}", "your answer")
        except pc.ConfigError as exc:
            prompt.say(f"  {exc}")
            shown = ""


def _key_named_by(message: str, specs: dict) -> str:
    """Read the validator's field prefix, never a name inside its rejected value."""
    field = message.partition(": ")[2].split(" ", 1)[0]
    return field if field in specs else ""


def _ask_default_off(
    prompt: Prompt, spec: pc.KeySpec, default: str, cleared: set[str]
) -> str:
    """Ask one default-off setting, where blank means 'leave it off'.

    A plain optional path or number has a trap here: Enter returns whatever is
    already offered, so there is no way back to off from the wizard. `none` (also
    `off`/`clear`) records an explicit clear, and `cleared` is what makes that
    decision survive a save for a key the previous file never mentioned, where a
    bare omission would keep inheriting the value the operator just rejected.
    """
    _explain(
        prompt,
        spec.name,
        extra=f"variable {spec.name}; blank leaves it off, 'none' clears it even "
        "when the shell carries a value, and Enter keeps one",
    )
    if default and spec.name in pc.GRAFANA_LIVE_KEYS:
        # A value this session can offer back is a value it would save again. For
        # the Grafana Live pair the one inherited from the shell may be one the
        # plan has just refused -- and the likely reason is that it holds the
        # secret, so it is not printed as a default either; Enter then keeps the
        # key as unsaid as it was.
        try:
            pc.validate_value(spec, default, "the value offered back")
        except pc.ConfigError:
            default = ""
    label = spec.prompt or f"{spec.name} ({spec.description})"
    while True:
        # Read verbatim: ' /dev/shm/mm-cache ' is a different directory than the one
        # the settings would hold after a trim, and this question is the operator's
        # chance to say which they meant.
        answer = prompt.ask_verbatim(label, default=default)
        if answer.strip().lower() in _CLEAR_ANSWERS:
            cleared.add(spec.name)
            return ""
        if answer != answer.strip():
            # No value in this refusal either: for the Grafana Live pair the
            # padded answer may be the token, and a typed mistake is not echoed
            # into the terminal any more than into a file.
            shown = (
                ""
                if spec.name in pc.GRAFANA_LIVE_KEYS
                else f", got {pc.quote_command_arg(answer)}"
            )
            prompt.say(f"  {spec.name} {pc.SPACE_RULE}{shown}")
            default = ""
            continue
        try:
            return pc.validate_value(spec, answer, "your answer")
        except pc.ConfigError as exc:
            prompt.say(f"  {exc}")
            default = ""


def clear_grafana_live(answers: dict[str, str], cleared: set[str]) -> None:
    """One clear of the Grafana Live destination is a clear of the whole pair.

    A credential with nowhere to push it is a half-set pair that is refused again,
    so the explicit blank has to cover both halves: that is what the next setup
    reads as off and what a shell still exporting the path cannot undo. Used for
    the advanced section and for the repair menu alike, so the two paths cannot
    come to mean different things from the one word.
    """
    if pc.GRAFANA_LIVE_URL_KEY in cleared:
        answers[pc.GRAFANA_LIVE_TOKEN_FILE_KEY] = ""
        cleared.add(pc.GRAFANA_LIVE_TOKEN_FILE_KEY)


def _ask_fixed(prompt: Prompt, spec: pc.KeySpec, default: str) -> str:
    """Menu entry for a managed key whose answers are a closed set.

    Booleans and declared choices get the numbered menu. The media-preprocessing
    device gets cpu, the model GPU (cuda:0 = GPU 0), the saved device when it is
    some other cuda:N, and a manual 'another GPU' row — every row carries a
    human label (the manual sentinel is never displayed), and nothing is ever
    inferred from a host GPU index. A saved value outside the managed set (an
    edited file) is rejected by the shared validator and re-asked instead of
    being accepted on Enter. Paths and numeric settings stay free text.
    """
    _explain(prompt, spec.name, extra=f"variable {spec.name}")
    accept = None
    if spec.kind == "bool":
        rows = [("true", "true"), ("false", "false")]
        accept = {word: "true" for word in pc.TRUE_VALUES} | {
            word: "false" for word in pc.FALSE_VALUES
        }
    elif spec.kind == "mm-device":
        rows = [
            ("cpu", "cpu — media preprocessing on the CPU"),
            ("cuda:0", "cuda:0 — GPU 0, the model's GPU"),
        ]
        if default.startswith("cuda:") and default != "cuda:0":
            rows.append((default, f"{default} — the device saved in this file"))
        rows.append(
            (
                _MANUAL,
                "another GPU — type its logical CUDA index "
                "(a number; the setup never maps the host GPU "
                "index to a CUDA id)",
            )
        )
    else:
        rows = [(c, c) for c in spec.choices]
    unsettable = spec.kind == "choice" and not spec.default
    while True:
        answer = prompt.choose(
            spec.prompt or spec.name, rows, default=default, accept=accept
        )
        if answer == _MANUAL:
            return _ask_cuda_id(prompt, spec, default)
        if not answer and default == "":
            if unsettable:
                # A closed set with no default of this utility's own: Enter is the
                # no-choice answer, and saves nothing (a blank already in the file
                # stays a blank, which suppresses the shell; an unmentioned key
                # stays unmentioned, which does not). Freezing one of the listed
                # values here would be the configurator making this operator's
                # choice for them.
                return ""
            # Nothing valid can be kept by Enter (the saved value was junk);
            # an explicit pick is required before anything is saved.
            prompt.say("  Pick one of the listed numbers for this setting.")
            continue
        try:
            return pc.validate_value(spec, answer, "your answer")
        except pc.ConfigError as exc:
            # A saved value outside the menu must not survive an Enter.
            prompt.say(f"  {exc}")
            default = ""


def _prompt_gpu(
    prompt: Prompt,
    answers: dict[str, str],
    name: str,
    spec,
    default: str,
    gpus: list[pc.Gpu],
    note: str,
) -> None:
    _explain(prompt, name, extra=f"variable {name}")
    # A saved file may hold anything under this key (age, hand edits), so the
    # shared validator decides whether the saved value may act as the menu's
    # Enter default or be assigned from it at all. An invalid one is named and
    # dropped — Enter then keeps the documented default instead of crashing the
    # later proposal validation (pc.config_from_text) with an uncaught
    # ConfigError. A valid
    # off-list value (e.g. a UUID of an unlisted device) is still preserved.
    if default:
        try:
            pc.validate_value(spec, default, "saved file")
        except pc.ConfigError as exc:
            prompt.say(f"  {exc}")
            prompt.say(
                "  Enter will use the default instead; pick another "
                "row or type a value to override it."
            )
            default = ""
    if gpus:
        # Menu numbers are UI positions; each row names the device index it
        # actually selects, so choice [1] can clearly mean GPU 0. One row per
        # card is as far as this menu goes: a two-rank selection is typed in the
        # manual row (or saved by hand), and the plan check counts it.
        prompt.say(
            "  One card per menu row; for a multi-rank launch, type every "
            "device once as a comma-separated list (for example 0,1)."
        )
        answer = prompt.choose(
            "GPU index or UUID to use",
            [(gpu.index, f"GPU index {gpu.index} — {gpu.name}") for gpu in gpus],
            default=default or "0",  # the documented default is GPU 0
            manual=(_MANUAL, "type another index or UUID, or a list of them"),
        )
        if answer != _MANUAL:
            # The menu can only return a listed index or the Enter default;
            # validate anyway so no path can bypass the shared rules.
            try:
                answers[name] = pc.validate_value(spec, answer, "your answer")
            except pc.ConfigError as exc:
                prompt.say(f"  {exc}")
            else:
                return
        label = "GPU index or UUID, or a comma-separated list (manual entry)"
    else:
        if note:
            prompt.say(f"  {note}")
        label = "GPU index or UUID, or a comma-separated list (manual entry)"
    answers[name] = prompt.ask_validated(label, spec, default=default or "0")


def run_session(
    mode: str,
    config_path: Path,
    environ: dict[str, str],
    prompt: Prompt,
    repo_root: Optional[Path] = None,
    home: Optional[Path] = None,
) -> int:
    repo_root = repo_root or pc.discover_repo_root()
    home = home or Path.home()
    # Resolve the chosen path once: the save target, the review messages, and
    # the printed next command must all name the identical absolute file, so a
    # relative --config still reloads correctly from any later directory.
    config_path = Path(config_path).expanduser().absolute()
    saved: dict[str, str] = {}
    preserved: dict[str, str] = {}
    existing_profile = ""
    if config_path.is_file():
        try:
            saved = pc.read_env_file(config_path)
            # The two Grafana Live names are checked here, at the read, and not
            # with the rest of the proposal: an unanswered question copies its
            # saved value straight into the review listing, and the value an
            # operator edited in by hand is likely to be the secret where the path
            # belongs. Refused by name, without the value, before a default or a
            # review line can repeat it, and with nothing written.
            live_specs = pc.specs_for(mode)
            for key, value in saved.items():
                if key in pc.GRAFANA_LIVE_KEYS and value:
                    pc.validate_value(live_specs[key], value, "the saved file")
        except pc.ConfigError as exc:
            prompt.say(f"Cannot read {config_path}: {exc}")
            return 2
        existing_profile = saved.pop(pc.PROFILE_KEY, "")
        specs = pc.specs_for(mode)
        preserved = {key: value for key, value in saved.items() if key not in specs}
        saved = {key: value for key, value in saved.items() if key in specs}
        prompt.say(f"Existing configuration: {config_path}")
    else:
        prompt.say(f"No saved configuration yet: {config_path}")

    prompt.say("")
    prompt.say(
        "Pennyroyal setup (BETA) writes one plain text file and starts " "nothing."
    )
    prompt.say("It will not download, install, start, or delete anything.")
    prompt.say(
        "The PLE embedding table has its own placement, chosen in the "
        "advanced section; it is separate from the RAM (HiCache) cache "
        "size asked below, and from the compiled-cache folders."
    )
    prompt.say(
        "Typing 'q' (or end of input) cancels; nothing is written until " "you confirm."
    )

    specs = pc.specs_for(mode)
    # A saved profile is normalized through the shared validator BEFORE it
    # becomes the menu default or a target lookup key: an older
    # 'container:next' file must preselect 'next', and a corrupt value must not
    # become a default that Enter would silently return (or crash the later
    # CONTAINER_DEFAULT_TARGET lookup). Enter on a fresh file keeps the current
    # default profile (native-MTP Flash-Next with FR-Spec).
    menu_default = pc.default_profile(mode)
    if existing_profile:
        try:
            menu_default = pc.validate_profile(existing_profile, mode)
        except pc.ConfigError as exc:
            prompt.say(f"  Saved profile is unusable: {exc}")
            menu_default = ""
    # The numbered profile menu is printed before the question is asked.
    while True:
        # Enter is allowed only once a valid row is the stated default; an
        # unusable saved profile forces an explicit valid choice (choose()
        # has no empty-default problem because the loop always re-asks).
        _explain(prompt, pc.PROFILE_KEY, extra=f"variable {pc.PROFILE_KEY}")
        candidate = prompt.choose(
            "Model profile",
            [(name, f"{name} — {pc.PROFILE_LABEL[name]}") for name in pc.PROFILES],
            default=menu_default or pc.PROFILES[0],
        )
        try:
            profile = pc.validate_profile(candidate, mode)
            break
        except pc.ConfigError as exc:
            prompt.say(f"  {exc}")
            menu_default = ""  # an empty Enter must ask again, never crash

    gpus, gpu_note = pc.discover_gpus()
    answers: dict[str, str] = {}
    # Keys answered with the clear word this session. Their blank is a decision,
    # not an omission, so it has to reach the file even when the previous file
    # never mentioned the key; an omitted key would keep inheriting instead.
    cleared: set[str] = set()

    prompt.say("")
    prompt.say("Downloaded model locations, caches, and GPU")
    prompt.say(
        "  Anything Pennyroyal can infer for a normal first run — the "
        "repository folder, the Python environment folder, the folder "
        "the container launch files go in, the cache folders, the "
        "graphics card, and the API port — is offered with that value "
        "already typed in; press Enter to keep it. A value already in "
        "this file wins over the suggestion. The remaining plumbing "
        f"stays in the advanced section: {_ADVANCED_NOTE}."
    )
    for name in ordered_names(mode):
        spec = specs[name]
        if spec.kind in ("bool", "choice", "mm-device"):
            answers[name] = _ask_fixed(
                prompt, spec, saved.get(name, "") or spec.default
            )
            continue
        default = saved.get(name, "")
        if name in ("HOST_NIXL_STORAGE_BASE", "NIXL_STORAGE_BASE"):
            # The disk tier is off, so this root is neither mounted nor
            # written: never make an operator name a path nothing uses.
            if answers.get("NIXL", "on") == "off" and not default:
                continue
        if name in ("GPU", "NVIDIA_GPU"):
            _prompt_gpu(prompt, answers, name, spec, default, gpus, gpu_note)
            continue
        if name == "TARGET_MODEL" and not default:
            default = (
                pc.CONTAINER_DEFAULT_TARGET[profile] if mode == "container" else ""
            )
        if name == "REPO_ROOT" and not default:
            default = str(repo_root)
        if name == "VENV_PATH" and not default:
            default = str(repo_root / ".venv")
        if name == "DRAFT_MODEL" and profile not in pc.DRAFT_PROFILES:
            # Only the DFlash2 profiles draft with a second checkpoint; a NEXTN
            # launch keeps its saved value (if any) instead of being asked about
            # a model its recipe never passes.
            continue
        if name == "NIXL_STORAGE_BASE" and not default and mode == "native":
            default = str(home / pc.DEFAULT_NATIVE_NIXL_BASE.removeprefix("~/"))
        if name == "LAUNCH_DIR" and not default:
            # The shipped default is ~/, resolved here through the caller's home
            # so a scripted run never lands in the real account.
            default = str(home / pc.DEFAULT_CONTAINER_LAUNCH_DIR.removeprefix("~/"))
        if name == "CACHE_BASE" and not default and mode == "native":
            default = str(home / pc.DEFAULT_NATIVE_CACHE_BASE.removeprefix("~/"))
        label = spec.prompt or f"{name} ({spec.description})"
        extra = ""
        if name == "PENNY_HICACHE_SIZE_GB":
            extra = (
                f"blank keeps this profile's qualified default "
                f"{pc.PROFILE_HICACHE_SIZE_GB[profile]} GB; anything from "
                f"1 GB up is honored"
            )
        _explain(prompt, name, extra=f"variable {name}{'; ' + extra if extra else ''}")
        default = default or spec.default
        allow_empty = bool(default) or name not in _ALWAYS_REQUIRED
        answers[name] = prompt.ask_validated(
            label, spec, default=default, allow_empty=allow_empty
        )
    if profile not in pc.DRAFT_PROFILES and "DRAFT_MODEL" in saved:
        # Preserved rather than asked, exactly as above. Switching from 27b to a
        # NEXTN profile keeps the old path in the file harmlessly; switching to
        # another draft profile went through the question above, so a stale 27B
        # draft can never ride along unexamined.
        answers["DRAFT_MODEL"] = saved["DRAFT_MODEL"]

    if prompt.confirm(
        "\nConfigure the advanced section (capacity, PLE placement, runtime "
        "identity, installation overrides)?",
        default=False,
    ):
        prompt.say(
            f"  The advanced section covers {_ADVANCED_NOTE}, plus the "
            "capacity and PLE knobs. Your saved overrides for "
            "them are offered as defaults, so Enter keeps what you "
            "already chose."
        )
        for name in ordered_names(mode, advanced=True):
            if name in answers:
                continue
            if pc.profile_unavailable(profile, name):
                # The recipe for this profile has no such knob (27b capacity,
                # TP, PLE placement); asking would offer tuning that cannot
                # reach the server. A saved value still comes through below.
                continue
            spec = specs[name]
            default = saved.get(name, "") or spec.default
            live_url = answers.get(
                pc.GRAFANA_LIVE_URL_KEY, saved.get(pc.GRAFANA_LIVE_URL_KEY, "")
            )
            if name == pc.GRAFANA_LIVE_TOKEN_FILE_KEY and not live_url:
                # Nothing to push to, so no credential path to name: the pair is
                # off, and a path a previous setup saved stays as saved (or goes
                # blank with the destination below, when this session cleared it).
                continue
            if spec.kind in ("bool", "choice", "mm-device"):
                answers[name] = _ask_fixed(prompt, spec, default)
                continue
            label = spec.prompt or f"{name} ({spec.description})"
            if name in _DEFAULT_OFF_KEYS:
                answers[name] = _ask_default_off(prompt, spec, default, cleared)
                continue
            _explain(prompt, name, extra=f"variable {name}")
            answers[name] = prompt.ask_validated(
                label,
                spec,
                default=default,
                allow_empty=bool(default) or spec.kind == "positive-int",
            )

    # Keys the wizard never asked about (the declined advanced section) stay
    # exactly as saved, so rerunning cannot quietly drop them.
    asked = set(answers)
    for name, value in saved.items():
        if name not in asked:
            answers[name] = value

    # The image preprocessing cache pair is resolved once, here, from the sources
    # this save owns - this session's answer, else the file's value, else what the
    # shell exports - and the rules the launcher applies to that pair are applied to
    # it and to nothing else. A container save records both halves, blanks included,
    # because the generated folder decides the pair from its own startup script:
    # freezing only the non-empty half left the settings, that file and a later reload
    # describing different launches. Natively the recipe reads the environment, so an
    # unsaved pair stays unsaved and keeps inheriting, as the documented precedence
    # says, and only a value that cannot be inherited as written (one with padding)
    # is taken into the questions below, where it can be repaired or switched off.
    pair = {
        name: (
            answers[name]
            if name in answers
            else saved[name] if name in saved else environ.get(name, "")
        )
        for name in pc.MM_CACHE_KEYS
    }
    for name, value in pair.items():
        if mode == "container":
            answers[name] = value
            if not value:
                cleared.add(name)
        elif value != value.strip():
            answers[name] = value

    # Clearing the Grafana Live destination turns the pair off, and the credential
    # goes with it: an explicit blank on both halves is what keeps a value the
    # caller's shell still exports from creeping back into the launch, and it is
    # what the next setup reads as 'off' rather than as an unfinished pair. Enter
    # is not a clear: an unsaved blank answer stays unsaid, so an exported pair
    # keeps inheriting, exactly as the documented precedence says.
    clear_grafana_live(answers, cleared)

    changed = {
        name: value for name, value in answers.items() if saved.get(name, "") != value
    }
    prompt.say("")
    prompt.say("Review")
    for name in sorted(answers):
        marker = "*" if name in changed else " "
        prompt.say(f"  {marker} {name}={pc.quote_value(answers[name])}")
    for name, value in sorted(preserved.items()):
        prompt.say(f"    {name}={pc.quote_value(value)}  (unrecognized key kept)")
    prompt.say(
        f"  {len(answers) - len(changed)} value(s) unchanged; 'q' "
        "cancels without writing."
    )

    # Validate the proposal in memory before touching anything: an invalid path
    # must not overwrite a good file or claim success. The user may correct the
    # named key, cancel, or explicitly save a not-ready-but-valid state.
    def entries(names: list[str]) -> list[tuple[str, str]]:
        # A blank that was either saved before or cleared in this session is a
        # deliberate suppression and is written as an explicit empty line; a new
        # optional blank that was never in the file stays omitted, so absence
        # keeps meaning 'inherited'.
        intentional = saved.keys() | cleared
        return [
            (name, answers[name])
            for name in names
            if name in answers and (answers[name] != "" or name in intentional)
        ]

    def proposed_text() -> str:
        """The file body this save would write, as one canonical value.

        The proposal below is parsed back out of these bytes instead of the raw
        answer dict, so a knob left on Enter is simply absent from both the
        generated launch and the saved file: what the wizard validated, what it
        generated and what run-penny later reloads cannot drift apart.
        """
        sections = [
            (
                "basic",
                entries(
                    [name for name in ordered_names(mode) if not specs[name].advanced]
                ),
            ),
            ("advanced (optional)", entries(ordered_names(mode, advanced=True))),
        ]
        # Saved private kernel-path escape hatches (never asked: default
        # selection owns those paths) re-save verbatim through this pass, the
        # same way the wizard's own answers do.
        asked_anywhere = {name for name, _ in sections[0][1]} | {
            name for name, _ in sections[1][1]
        }
        private = entries(
            [name for name in sorted(answers) if name not in asked_anywhere]
        )
        if private:
            sections.append(("private overrides (kept as saved)", private))
        if preserved:
            sections.append(("kept from the previous file", sorted(preserved.items())))
        header = (
            "# Pennyroyal saved configuration "
            f"({mode}); written by ./configure-penny.",
            "# Plain KEY=value lines. This file is never shell-sourced or eval'd.",
            "# Saved values win over the inherited environment; unset keys keep the",
            "# recipe defaults documented in the Pennyroyal guides.",
            f"{pc.PROFILE_KEY}={pc.quote_value(profile)}",
        )
        return pc.serialize_env(sections, header=header)

    attempt = 0
    body = ""
    while True:
        body = proposed_text()
        # Validate before the line-oriented file roundtrip can normalize a
        # value or turn an embedded newline into a different setting.
        raw_pair = {
            name: (
                answers[name]
                if name in answers
                and (answers[name] != "" or name in saved or name in cleared)
                else environ.get(name, "")
            )
            for name in pc.MM_CACHE_KEYS
        }
        problems = pc.mm_cache_pair_problems(raw_pair)
        if problems:
            plan = None
            issues = [pc.Issue("error", message, key=key) for key, message in problems]
        else:
            try:
                config = pc.config_from_text(
                    mode, body, config_path, "proposed answers (not saved yet)"
                )
            except pc.ConfigError as exc:
                key = _key_named_by(str(exc), specs)
                if key not in pc.MM_CACHE_KEYS:
                    raise
                plan, issues = None, [pc.Issue("error", str(exc), key=key)]
            else:
                # This save creates a new folder. Inspect its actual startup after
                # writing, not the old folder the operator is regenerating.
                # A save writes a new folder, so the folder being replaced has
                # no vote on these answers; the startup file this save writes is
                # inspected after the write instead.
                plan = pc.build_plan(
                    mode,
                    config,
                    environ,
                    repo_root=repo_root,
                    check_mounted_cache=False,
                    adopt_generated=False,
                )
                if not plan.errors:
                    break
                issues = list(plan.errors)
        prompt.say("")
        prompt.say("Not ready to save — fix these or cancel:")
        for issue in issues:
            prompt.say(f"  ERROR: {issue.message}")
        attempt += 1
        if attempt >= 4:
            prompt.say(
                "Too many failed attempts; the existing file was left " "untouched."
            )
            return 4
        correctable = [
            issue
            for issue in issues
            if issue.key
            and issue.key in specs
            and (
                not issue.overridable or issue.key in answers or issue.key in preserved
            )
        ]
        choices = sorted({issue.key for issue in correctable})
        cache_errors = [issue for issue in issues if issue.key in pc.MM_CACHE_KEYS]
        if cache_errors:
            # An inherited pair may have no saved answers yet. Let the operator
            # repair either half, including clearing a directory that lacks a budget.
            choices = list(
                dict.fromkeys(
                    choices
                    + [issue.key for issue in cache_errors]
                    + list(pc.MM_CACHE_KEYS)
                )
            )
        live_errors = [issue for issue in issues if issue.key in pc.GRAFANA_LIVE_KEYS]
        if live_errors:
            # Same for a half Grafana Live pair the caller's shell may have given
            # this save without ever being asked about it: name both halves.
            choices = list(
                dict.fromkeys(
                    choices
                    + [issue.key for issue in live_errors]
                    + list(pc.GRAFANA_LIVE_KEYS)
                )
            )
        options = [(key, f"re-enter {key}") for key in choices]
        # 'Save anyway' keeps its meaning for every other setting, but the image
        # cache pair is one decision: a settings file that cannot state it, and the
        # startup script generated from it, are not written on a maybe. A topology
        # these settings cannot house is decided the same way -- the launcher stops
        # on it every time, so this save repairs it or writes nothing.
        fatal = [issue for issue in issues if not issue.overridable]
        if not cache_errors and not fatal:
            options.append(
                ("s", "save despite these errors (--check keeps " "reporting them)")
            )
        elif fatal:
            prompt.say(
                "  Not saveable as-is: repair a listed key, or cancel and make "
                "the edit the error above names."
            )
        options.append(("c", "cancel; nothing is written"))
        choice = prompt.choose(
            "Fix one setting, save anyway, or cancel", options, default="c"
        )
        if choice == "s":
            prompt.say(
                "Saving despite the errors; --check will keep reporting " "them."
            )
            break
        if choice not in choices:
            prompt.say("Cancelled; nothing was written.")
            return 3
        spec = specs[choice]
        current = answers.get(choice, preserved.get(choice, environ.get(choice, "")))
        if spec.kind in ("bool", "choice", "mm-device"):
            answers[choice] = _ask_fixed(prompt, spec, current)
        elif choice in _DEFAULT_OFF_KEYS:
            answers[choice] = _ask_default_off(prompt, spec, current, cleared)
        else:
            answers[choice] = prompt.ask_validated(
                f"  new value for {choice}",
                spec,
                default=current,
                allow_empty=spec.kind == "positive-int",
            )
        # A destination cleared at this menu clears the credential with it, the
        # way clearing it at its own question does, or the inherited path this
        # save was refused over is still in the answers one Enter later.
        clear_grafana_live(answers, cleared)

    # Every save is a set of brand-new ordinary files. The existing settings
    # file is this session's input, never its target: nothing here overwrites,
    # renames, removes or backs up a previous file. The fresh names are chosen
    # BEFORE the consent gate so the question, the write and the printed
    # commands all name the identical new outputs - and a save that cannot
    # complete never advertises a launch it did not fully write.
    stamp = pc.save_stamp()
    new_config = pc.timestamped_new_path(config_path, stamp)
    if mode == "container":
        # The saved settings and the generated launch belong to one set: the
        # new output directory is recorded in the new file, so a later
        # --check --config <that file> resolves exactly this launch.
        answers["LAUNCH_DIR"] = str(
            pc.timestamped_new_path(plan.launch_dir, stamp, directory=True)
        )
        # Whatever the generated startup file and run.sh freeze cannot be left
        # to the shell that happened to run this save: the folder keeps the
        # value, so the settings it was generated from say the same thing and a
        # later check without that export still reads the real topology.
        for name in ("TP_SIZE", "SGLANG_MM_PREPROCESS_DEVICE", pc.MOE_RUNNER_KEY):
            value = plan.env.get(name, "")
            if value and name not in config.values and name not in config.unknown:
                answers[name] = value
        body = proposed_text()
        try:
            config = pc.config_from_text(mode, body, new_config, "this save")
        except pc.ConfigError as exc:
            prompt.say(f"Cannot save: {exc}")
            return 4
        plan = pc.build_plan(
            mode, config, environ, repo_root=repo_root, adopt_generated=False
        )
        for issue in plan.errors:
            if not issue.overridable:
                prompt.say(f"Cannot save: {issue.message}")
                return 4
    generated = []
    try:
        generated = _generated_container_files(mode, plan)
    except pc.ConfigError as exc:
        # Nothing in this save can be written, so nothing is: a broken template
        # is named instead of leaving the settings next to old launch files.
        prompt.say(f"\nCannot write the container launch files: {exc}")
        prompt.say(
            "Nothing was written; correct the template folder and save " "again."
        )
        return 4
    question = f"\nSave a new settings file as {new_config}?"
    if generated:
        question += f"\nWrite the generated launch files in {plan.launch_dir}?"
    if not prompt.confirm(question, default=True):
        prompt.say("Cancelled; nothing was written.")
        return 3

    # One exclusive-create call for the whole set: exactly the bytes the
    # proposal above was validated and generated from. A destination that
    # already exists is refused (never replaced), and on any failure the new
    # files and folders this save made are deleted again; every earlier file
    # stays exactly as it was, byte for byte and mode for mode.
    try:
        written = pc.create_new_files(
            [(new_config, body), *generated], private=(new_config,)
        )
    except pc.ConfigError as exc:
        prompt.say(f"\nCannot save: {exc}")
        prompt.say(
            "Nothing was written; this save's new files were removed again "
            "and every earlier file is untouched."
        )
        return 4
    prompt.say(f"Saved {new_config}")
    # Rebuild from the file that was just written: the plan printed below is then
    # the plan run-penny (or the generated run.sh) will build from it, and its
    # notes speak about the state after the save, not before it.
    plan = pc.build_plan(
        mode,
        pc.load_config(mode, new_config, environ, repo_root),
        environ,
        repo_root=repo_root,
        adopt_generated=False,
    )
    if mode == "container":
        # Generation belongs to the save, never to the launch: the operator
        # edits run.sh and the startup script by hand afterwards, and nothing
        # here rewrites them when the container starts. Only a set that is
        # fully on disk gets its start command printed above the plan.
        prompt.say("")
        prompt.say(f"Launch files written in {plan.launch_dir}")
        for path in written:
            if path != new_config:
                prompt.say(f"  {path}")
        prompt.say(
            f"Start it with: cd "
            f"{pc.quote_command_arg(str(plan.launch_dir))}"
            " && ./run.sh"
        )
    prompt.say("")
    prompt.say(pc.format_plan(plan))
    return 0


def _generated_container_files(mode: str, plan: pc.Plan) -> list[tuple[Path, str]]:
    """The launch files this save would write, or [] when it writes none.

    Reading them here (not inside the writer) is what lets one confirmation name
    every file the save touches before a single byte changes. A broken template
    is a ConfigError, which the caller already surfaces as a failure to save.
    """
    if mode != "container":
        return []
    return pc.container_launch_files(plan)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="configure-penny",
        description="Interactively write the saved Pennyroyal configuration.",
        epilog=pc.HELP_EPILOG,
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--native",
        action="store_const",
        const="native",
        dest="mode",
        help="configure the native launcher (default)",
    )
    group.add_argument(
        "--container",
        action="store_const",
        const="container",
        dest="mode",
        help="configure the prebuilt container "
        "launch files (run.sh + startup "
        "script)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="explicit config path instead of the default one",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="accept the save confirmation (scripted runs)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate the saved file and exit; writes nothing",
    )
    parser.add_argument(
        "--show-config",
        action="store_true",
        help="show the resolved configuration and exit",
    )
    parser.add_argument(
        "--print-env",
        action="store_true",
        help="print the saved file as .env body text and exit",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="machine-readable output between JSON markers",
    )
    parser.set_defaults(mode="native")
    args = parser.parse_args(argv)

    environ = dict(os.environ)
    report = [
        option
        for option in ("--check", "--show-config", "--print-env", "--json")
        if getattr(args, option.lstrip("-").replace("-", "_"))
    ]
    if report:
        argv = ["--mode", args.mode]
        if args.config is not None:
            argv += ["--config", str(args.config)]
        return pc.main(argv + report)
    repo_root = pc.discover_repo_root()
    config_path = (
        Path(args.config)
        if args.config is not None
        else pc.discover_config_path(args.mode, environ, repo_root)[0]
    )
    prompt = Prompt(assume_yes=args.yes)
    # Tests and scripted runs can isolate the home-directory defaults without
    # touching the real account.
    home = Path(environ.get("PENNYROYAL_TEST_HOME") or Path.home())
    try:
        return run_session(
            args.mode, config_path, environ, prompt, repo_root, home=home
        )
    except Cancelled:
        prompt.say("\nCancelled; nothing was written.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
