#!/usr/bin/env python3
"""Saved Pennyroyal settings: parse, validate, resolve, and display them.

This module is the single shared source of truth for the non-interactive
launch path (``run-penny``, ``configure-penny --check``) and the interactive
front end. It is CPU-only on purpose: nothing here imports the model stack,
CUDA, or torch, so validation works on a machine with no GPU.

The saved file is a plain user-owned .env-style file: ``KEY=value`` lines plus
``#`` comments. It is never shell-sourced or eval'd; the reader unquotes
verbatim, so spaces, ``$``, and quotes survive a save/load round trip, and the
same quoting also survives the manual ``docker compose`` .env file.

Precedence (stated the same way in --help and the examples):
  1. an explicit ``--config PATH`` wins over default discovery;
  2. a key saved in the config file wins over the inherited environment;
  3. a recipe-specific key that is not saved keeps the value it inherited from
     the environment, or the recipe's own default when nothing is set here.
This utility never rewrites recipe defaults; unset means "the recipe decides".

An explicit save (``./configure-penny``) never replaces anything: it writes a
NEW timestamped settings file beside its input and, for ``--container``, a new
timestamped folder of ordinary launch files, then prints the command that uses
exactly those new outputs. Previous files stay untouched for the operator to
rename, move or delete themselves; there is no pointer, symlink or registry.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Mapping, Optional

# --------------------------------------------------------------------------
# Profiles, recipes, and the keys a saved configuration may hold
# --------------------------------------------------------------------------

PROFILE_KEY = "PENNYROYAL_PROFILE"
MODES = ("native", "container")
PROFILES = ("next", "next-plain", "27b", "next-dflash2")
RECIPE_BY_PROFILE = {
    "next": "serve-flash-next-frspec.sh",
    "next-plain": "serve-flash-next.sh",
    "next-dflash2": "serve-flash-next-dflash2.sh",
    "27b": "serve-qwen38-27b-dflash2.sh",
}
# As of 3.2 the two native-MTP Flash-Next profiles are the only maintained
# launch path and keep receiving updates and testing; the 27B and Flash-Next
# DFlash2 profiles are deprecated (legacy IDs and saved selections still load,
# and the ordinary native-MTP profile stays the default). The label is where the
# wizard, the saved-config summary, and --show-config describe each profile.
PROFILE_LABEL = {
    "next": "Flash-Next NVFP4 + FR-Spec/native NEXTN MTP (default)",
    "next-plain": "Flash-Next NVFP4 + native NEXTN MTP without FR-Spec",
    "next-dflash2": "Flash-Next NVFP4 + DFlash2 (DFLASH, FR-Spec, routed widths) (deprecated)",
    "27b": "Qwen3.8-27B FP8 + DFlash2 (deprecated)",
}
# The --hicache-size literals the serve recipes pass when the operator
# chose nothing. --hicache-size counts decimal GB (server_args.hicache_size is
# an INT and the host pool sizes itself at host_size * 1e9 bytes), not GiB.
PROFILE_HICACHE_SIZE_GB = {
    "next": "32",
    "next-plain": "32",
    "next-dflash2": "32",
    "27b": "96",
}
CONTAINER_MODELS_TARGET = "/models"
DEFAULT_IMAGE = "ghcr.io/jpezzulli/sglang-rtxpro6000:v3.2.2"
COMPOSE_RELPATH = "docker/pennyroyal/compose.yaml"
# The accepted manual container path: an ordinary host run.sh plus a mounted,
# user-editable directory of SGLang startup scripts and NIXL TOMLs. The beta
# configurator generates copies of these files when the operator saves; the
# generated launch itself needs no host Python, no source checkout, no Compose,
# no .env and no configurator at container boot.
LAUNCH_RELPATH = "docker/pennyroyal/launch"
STARTUP_BY_PROFILE = {
    "next": "start-flash-next-frspec.sh",
    "next-plain": "start-flash-next.sh",
    "next-dflash2": "start-flash-next-dflash2.sh",
    "27b": "start-27b-dflash2.sh",
}
NIXL_TOML_BY_PROFILE = {
    "next": "nixl-posix-frspec.toml",
    "next-plain": "nixl-posix.toml",
    "next-dflash2": "nixl-posix.toml",
    "27b": "nixl-posix.toml",
}
# The optional Grafana Live push is one pair: where to push, and the path of the
# file that holds the Grafana-issued bearer token. Neither line exists by
# default, which is how every launch stayed before the pair existed. The runtime
# reads the token file itself: this program never opens, copies, prints or
# rewrites it, so neither half of the pair can carry the secret.
GRAFANA_LIVE_URL_KEY = "PENNY_GRAFANA_LIVE_URL"
GRAFANA_LIVE_TOKEN_FILE_KEY = "PENNY_GRAFANA_LIVE_TOKEN_FILE"
GRAFANA_LIVE_KEYS = (GRAFANA_LIVE_URL_KEY, GRAFANA_LIVE_TOKEN_FILE_KEY)
GRAFANA_LIVE_PUSH_ROUTE = "/api/live/push/"
GRAFANA_LIVE_URL_RULE = (
    f"must be a ws:// or wss:// destination ending {GRAFANA_LIVE_PUSH_ROUTE}"
    "<stream id>: a host or bracketed IPv6, an optional numeric port, an "
    "optional proxy path in front of the route, a stream id of letters, digits, "
    "'-' and '_', and no user info, password, query, fragment, space or "
    "credential anywhere in it"
)
# One host, one optional port, proxy path segments without a '/', then the fixed
# route and its one-segment id. No nested quantifier over a class that can
# itself match '/', so a wrong tail cannot backtrack into a pass.
GRAFANA_LIVE_URL_RE = re.compile(
    r"^(?:ws|wss)://"
    r"(?:[A-Za-z0-9][A-Za-z0-9.\-]*|\[[0-9A-Za-z:.%]+\])"
    r"(?::[1-9][0-9]{0,4})?"
    r"(?:/[A-Za-z0-9.\-_~%+]+)*"
    + re.escape(GRAFANA_LIVE_PUSH_ROUTE)
    + r"[A-Za-z0-9_-]+$"
)
GRAFANA_LIVE_TOKEN_FILE_RULE = (
    "must be the absolute path of the file holding the token (inside a "
    "container, the path inside it), not the token itself"
)
# Runtime settings the mounted startup scripts deliberately leave to the
# container environment, so the generated run.sh forwards them with -e. This is
# exactly the list the manual docker/pennyroyal/compose.yaml environment block
# forwards beyond the knobs the startup file states itself: dropping one here
# would silently lose a setting the compose path already honours.
#
# FLASHINFER_GDN_FP16_ACCUM_MMA is the accepted private GDN override rather
# than a KeySpec: the wizard never asks for it, and the 27b recipe does not name
# it at all (Triton GDN), so a saved value there is unused, never refused.
# The five execution-path overrides are the same kind of knob (measured on the
# 3.2.0-tp2-test image, promoted to the FR-Spec TP2 default in 3.2.1): no wizard
# question, no startup-script setting line, and both FR-Spec entry points read them
# at dispatch. A saved blank for one of them is the explicit answer "keep the
# default" (at TP2 on FR-Spec the SM12x runner and the lever on, everywhere the
# untouched launch), so the generated
# launch has to carry the empty pair rather than drop it and let the caller's shell
# answer.
EXPERIMENTAL_EXEC_KEYS = (
    "PENNY_MOE_RUNNER_BACKEND",
    "QWEN_J_WIDE_FP8LIN",
    "QWEN_EP_HC_WIDE",
    "QWEN_I_WIDE_LMHEAD",
    "QWEN_A_MQA_DEC_GRP",
    "TOKENIZERS_PARALLELISM",
)
CONTAINER_PASSTHROUGH_KEYS = (
    "SGLANG_HICACHE_NIXL_MAX_CACHE_GB",
    "SGLANG_HICACHE_TORCH_PINNED_ALLOC",
    "SGLANG_SM120_ONLINE_MXFP8",
    "SGLANG_FORWARD_UNKNOWN_TOOLS",
    "PENNY_PLE_NVME_MODEL",
    "MAX_TOTAL_TOKENS",
    "PENNY_REASONING_EFFORT",
    "NCCL_P2P_DISABLE",
    "FLASHINFER_GDN_FP16_ACCUM_MMA",
    GRAFANA_LIVE_URL_KEY,
    GRAFANA_LIVE_TOKEN_FILE_KEY,
) + EXPERIMENTAL_EXEC_KEYS
# Settings that only mean something while the disk tier is mounted, so a
# generated launch with the tier off does not carry them at all.
DISK_ONLY_KEYS = ("SGLANG_HICACHE_NIXL_MAX_CACHE_GB",)
# The optional image preprocessing cache is one pair: a private directory the
# tokenizer workers share, and the MiB (1024*1024 bytes) budget that directory
# may use. Neither setting exists by default, which is how every launch stayed
# exactly what it was before the pair existed: a budget on its own is the
# existing per-worker cache, an explicit 0 included. The pair is the startup
# file's own setting on the container routes, exactly like the width policy, so
# it is not in the passthrough list above; compose.yaml forwards it for the
# operators who run an image profile instead of a startup file.
MM_CACHE_DIR_KEY = "PENNY_MM_PREPROCESS_CACHE_DIR"
MM_CACHE_SIZE_KEY = "PENNY_MM_PREPROCESS_CACHE_SIZE_MB"
# The budget rule in the one wording the validator, the plan check and the
# launcher helper all use, so a refusal reads the same from any of the three.
MIB_BUDGET_RULE = "must be a whole number of MiB (1 MiB = 1048576 bytes)"
ABSOLUTE_DIR_RULE = "must be an absolute directory"
SPACE_RULE = "must not have leading or trailing spaces"
# A budget is a count of MiB, so digits and nothing else: this is the same rule the
# shared launcher helper applies, leading zeros included.
WHOLE_MIB_RE = re.compile(r"^[0-9]+$")
# The one public selector for the native-MTP width policy, and the profiles that
# have it at all: the DFlash2 profiles route their own widths and never read it.
MTP_POLICY_KEY = "PENNY_MTP_POLICY"
MTP_POLICY_CHOICES = ("tiered", "adaptive", "fixed-w4")
# What one of these launches routes when no policy is named: fixed-w4 for the
# single-GPU FR-Spec Next launch, tiered for every other native-MTP topology (TP2
# and up, and next-plain). The key carries no KeySpec default, so an answer of
# nothing saves nothing and lets the launch's own files answer -- which is also how
# an image predating that resolution keeps the tiered it was qualified with. An
# explicit saved or inherited value, tiered included, keeps precedence.
MTP_POLICY_DEFAULT = "tiered"
MTP_POLICY_DEFAULT_TP1 = "fixed-w4"
MTP_POLICY_PROFILES = ("next", "next-plain")
# name: (bundled policy file, --speculative-num-steps, --speculative-num-draft-tokens)
# Kept in step with configs/pennyroyal/mtp-policy.sh, which is what the launch
# itself reads; the check test compares the two so neither can drift alone.
MTP_POLICY_SPEC = {
    "tiered": ("adaptive-next.json", "7", "8"),
    "adaptive": ("adaptive-next-v3.0.2.json", "7", "8"),
    "fixed-w4": ("adaptive-next-fixed-w4.json", "3", "4"),
}
MTP_POLICY_NOTE = {
    "tiered": "block 8 at one running request, block 4 at two or more",
    "adaptive": "the v3.0.2 policy: block 4 or 8 at one request under the "
    "existing hold, block 4 at two or more",
    "fixed-w4": "block 4 at every concurrency",
}
# Knobs the 27b recipe fixes in its own launch line (None: it has no such flag)
# rather than reading from the environment, so a saved choice there cannot
# reach the server. Values copied from configs/pennyroyal/
# serve-qwen38-27b-dflash2.sh; the Next profiles read all of these from the
# environment and are not listed.
PROFILE_PINNED_KEYS = {
    # The routed Flash-Next profile has no block-width knob: the policy fixes
    # 6 at C1 and 4 at C2+, so the 3.0-era SPECULATIVE_NUM_DRAFT_TOKENS setting
    # is named as unavailable instead of being forwarded and ignored.
    "next-dflash2": {"SPECULATIVE_NUM_DRAFT_TOKENS": None},
    "27b": {
        "MAX_RUNNING_REQUESTS": "4",
        "MAX_MAMBA_CACHE_SIZE": "24",
        "TP_SIZE": "1",
        "PENNY_PLE_BACKEND": "ram",
    },
}
# Asked about for the Next profiles, meaningless for 27b, and harmless when an
# older file still carries it: hidden from the wizard, never refused.
# PENNY_MTP_POLICY is not a setting of either DFlash2 recipe (each routes its own
# width from its own policy file), so setup does not offer it there. Hidden
# rather than refused: an operator who exports the native selector globally, or
# who saved it before switching profile, must still be able to switch, and the
# value is simply unread by those recipes and those startup files.
PROFILE_HIDDEN_KEYS = {
    "27b": ("PENNY_PLE_NVME_MODEL", MTP_POLICY_KEY),
    "next-dflash2": (MTP_POLICY_KEY,),
}
NATIVE_CONFIG_RELPATH = ".config/pennyroyal/pennyroyal.env"
CONTAINER_CONFIG_RELPATH = ".config/pennyroyal/pennyroyal-container.env"
DEFAULT_CONTAINER_LAUNCH_DIR = "~/pennyroyal-container"
RECIPE_DIR_RELPATH = "configs/pennyroyal"
DEFAULT_NATIVE_CACHE_BASE = "~/.cache/pennyroyal"
DEFAULT_NATIVE_NIXL_BASE = "~/.local/share/pennyroyal/nixl"
TRUE_VALUES = ("1", "true", "yes", "y", "on")
FALSE_VALUES = ("0", "false", "no", "n", "off")
JSON_BEGIN = "=== PENNYROYAL_CONFIG_JSON ==="
JSON_END = "=== PENNYROYAL_CONFIG_END ==="

# Best-effort Next/27B sanity signal using the metadata the qualified
# checkpoints actually ship (architectures plus top-level and text_config
# model_type). next-plain is a Next profile. Unknown architectures stay valid
# so a supported custom quant checkpoint is never rejected by name; the
# recipes keep ownership of weight-format and tokenizer checks, and we never
# read all the weights here.
MODEL_METADATA = {
    "next": ("Qwen4ExpForConditionalGeneration", "qwen4_exp", "qwen4_exp_text"),
    "27b": ("Qwen3_5ForConditionalGeneration", "qwen3_5", "qwen3_5_text"),
}
# Profile families: next, next-plain and next-dflash2 share the Next checkpoint
# family, and a profile's family is what the metadata sanity check compares to.
PROFILE_FAMILY = {
    "next": "next",
    "next-plain": "next",
    "next-dflash2": "next",
    "27b": "27b",
}
# Profiles whose recipe names a draft checkpoint, so a saved configuration
# without DRAFT_MODEL is an error rather than a missing optional path.
DRAFT_PROFILES = ("27b", "next-dflash2")

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_INT_RE = re.compile(r"^[0-9]+$")
_POSITIVE_INT_RE = re.compile(r"^[1-9][0-9]*$")
_NUMBER_RE = re.compile(r"^(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)$")
_TOKEN_RE = re.compile(r"^[A-Za-z0-9._:/=-]+$")
_MM_DEVICE_RE = re.compile(r"^(?:cpu|cuda:[0-9]+)$")
_SPECIAL_COMMENT_RE = re.compile(r"(?:^|\s)#")


class ConfigError(Exception):
    """A saved or generated setting is unusable."""


@dataclass(frozen=True)
class KeySpec:
    name: str
    description: str
    kind: str = "str"
    choices: tuple[str, ...] = ()
    default: str = ""
    advanced: bool = False
    prompt: str = ""


SHARED_KEYS: tuple[KeySpec, ...] = (
    KeySpec(
        "TARGET_MODEL",
        "target checkpoint directory",
        "path",
        prompt="Downloaded target model directory",
    ),
    KeySpec(
        "DRAFT_MODEL",
        "draft checkpoint directory (the DFlash2 profiles)",
        "path",
        prompt="Downloaded draft model directory (DFlash2 profiles only)",
    ),
    KeySpec(
        "SGLANG_HICACHE_NIXL_MAX_CACHE_GB",
        "soft byte budget for the NIXL FILE cache dirs, in GiB "
        "(0 = no cap: the cache stays on and keeps growing)",
        "nonneg-number",
        default="0",
        prompt="Disk budget for the persistent NIXL cache, in GiB "
        "(0 = unlimited budget, not an off switch)",
    ),
    KeySpec(
        "PENNY_HICACHE_SIZE_GB",
        "host-RAM HiCache tier in decimal GB (blank = the recipe's "
        "qualified default: 32 for the Next profiles, 96 for 27b)",
        "positive-int",
        prompt="RAM (HiCache) cache size in GB (1 GB = 1e9 bytes, not GiB; "
        "blank = the recipe's default for this profile)",
    ),
    KeySpec(
        "SGLANG_HICACHE_TORCH_PINNED_ALLOC",
        "pinned host memory for HiCache transfers under WSL2 (off keeps "
        "the default host-register allocator)",
        "bool",
        default="false",
        advanced=True,
        prompt="WSL2 host-memory workaround (true or false)",
    ),
    KeySpec(
        "NIXL",
        "persistent NIXL disk cache tier (on is the qualified default; off "
        "keeps the GPU radix cache and the host-RAM HiCache tier and deletes "
        "nothing)",
        "choice",
        ("on", "off"),
        default="on",
        prompt="Disk cache tier via NIXL (on or off)",
    ),
    KeySpec(
        "TP_SIZE",
        "tensor-parallel ranks (blank = the recipe's qualified " "TP1)",
        "positive-int",
        advanced=True,
        prompt="Tensor-parallel ranks (blank = recipe default)",
    ),
    KeySpec(
        "PENNY_PLE_BACKEND",
        "PLE table placement",
        "choice",
        ("ram", "nvme"),
        default="ram",
        advanced=True,
        prompt="PLE placement (ram or nvme)",
    ),
    KeySpec(
        "PENNY_PLE_NVME_MODEL",
        "prepared NVMe PLE snapshot directory",
        "path",
        advanced=True,
        prompt="Prepared NVMe PLE snapshot directory",
    ),
    KeySpec(
        "SGLANG_SM120_ONLINE_MXFP8",
        "online FP8 kernel path (blank = automatic: eligible Flash-Next SM120 "
        "launches use the accepted rowwise-FP8 paths on their own; a saved "
        "true/false is the private compatibility escape hatch)",
        "bool",
        advanced=True,
    ),
    KeySpec(
        "SGLANG_MM_PREPROCESS_DEVICE",
        "media preprocessing device",
        "mm-device",
        default="cpu",
        prompt="Media preprocessing device (cpu or cuda:N)",
    ),
    KeySpec(
        MM_CACHE_DIR_KEY,
        "private directory the tokenizer workers share for image preprocessing "
        "(blank = off; needs a positive budget; inside a container this is the "
        "path in the container, e.g. /cache/<name> or /dev/shm/<name>)",
        "path",
        advanced=True,
        prompt="Shared image preprocessing cache directory "
        "(blank = off; a positive MiB budget is required with it)",
    ),
    KeySpec(
        MM_CACHE_SIZE_KEY,
        "image preprocessing cache budget in MiB (1 MiB = 1024*1024 bytes); "
        "blank = the runtime's own default, 0 = no cache at all, and a shared "
        "directory needs a positive value",
        "mib",
        advanced=True,
        prompt="Image preprocessing cache budget in MiB "
        "(0 = off; a shared directory needs a positive value)",
    ),
    KeySpec(
        "SGLANG_FORWARD_UNKNOWN_TOOLS",
        "forward unknown tool names",
        "bool",
        default="true",
        advanced=True,
        prompt="Forward unknown tool names (true or false)",
    ),
    KeySpec(
        MTP_POLICY_KEY,
        "native-MTP width policy: "
        + ", ".join(MTP_POLICY_CHOICES)
        + " (the native-MTP profiles only; blank = the recipe's own policy for "
        "this topology)",
        "choice",
        MTP_POLICY_CHOICES,
        advanced=True,
        prompt="MTP width policy (blank = the recipe's own policy for this "
        "topology: fixed-w4 for single-GPU next, tiered otherwise; name "
        "tiered or adaptive to choose a different one)",
    ),
    KeySpec(
        "MAX_RUNNING_REQUESTS",
        "admitted requests (empty = recipe default)",
        "positive-int",
        advanced=True,
        prompt="Max running requests (empty = recipe default)",
    ),
    KeySpec(
        "MAX_MAMBA_CACHE_SIZE",
        "recurrent-state slots (empty = recipe default)",
        "positive-int",
        advanced=True,
        prompt="Max mamba cache size (empty = recipe default)",
    ),
    KeySpec(
        "MAX_TOTAL_TOKENS",
        "shared KV token cap (empty = sized from profiled memory)",
        "positive-int",
        advanced=True,
        prompt="Max total tokens (empty = automatic KV sizing)",
    ),
    KeySpec(
        GRAFANA_LIVE_URL_KEY,
        "Grafana Live push destination: ws:// or wss:// …"
        f"{GRAFANA_LIVE_PUSH_ROUTE}<stream id> (blank = Live off)",
        "live-url",
        advanced=True,
        prompt="Grafana Live push URL (blank = off; "
        f"wss://host/api/live/push/<stream id>, or the same under a proxy path)",
    ),
    KeySpec(
        GRAFANA_LIVE_TOKEN_FILE_KEY,
        "file the runtime reads the Grafana Live bearer token from (a path, "
        "never the token; blank = Live off)",
        "live-token-file",
        advanced=True,
        prompt="Grafana Live token file path (blank = off; the file holding "
        "the token, not the token itself)",
    ),
)

NATIVE_KEYS: tuple[KeySpec, ...] = (
    KeySpec(
        "REPO_ROOT",
        "Pennyroyal repository directory",
        "path",
        prompt="Where your Pennyroyal folder is (the one holding run-penny)",
    ),
    KeySpec(
        "VENV_PATH",
        "virtualenv that contains bin/sglang",
        "path",
        prompt="Your Python environment folder (the one with bin/sglang)",
    ),
    KeySpec(
        "SGLANG_EXE",
        "sglang executable override",
        "path",
        advanced=True,
        prompt="Expert: the exact sglang program to run",
    ),
    KeySpec(
        "PYTHON",
        "python interpreter override",
        "path",
        advanced=True,
        prompt="Expert: the exact python program to run",
    ),
    KeySpec(
        "CACHE_BASE",
        "compiler and runtime cache root",
        "path",
        prompt="Folder for the compiled and runtime caches",
    ),
    KeySpec(
        "NIXL_STORAGE_BASE",
        "persistent NIXL FILE cache root",
        "path",
        prompt="Folder for the persistent NIXL cache on disk",
    ),
    KeySpec(
        "PENNY_BUILD_JOBS",
        "first-start compile jobs (empty = 4)",
        "positive-int",
        advanced=True,
        prompt="Build jobs for first-start compilation (empty = recipe default)",
    ),
    KeySpec(
        "NIXL_PREFIX",
        "NIXL install prefix outside the linker path",
        "path",
        advanced=True,
        prompt="Expert: where NIXL is installed, when that prefix is "
        "outside the normal linker path",
    ),
    KeySpec(
        "GPU",
        "GPU index or UUID used for the model, or a comma-separated list of "
        "them for a multi-rank launch (e.g. 0,1)",
        "gpu",
        default="0",
        prompt="GPU index or UUID (or a list, e.g. 0,1)",
    ),
)

CONTAINER_KEYS: tuple[KeySpec, ...] = (
    KeySpec(
        "PENNYROYAL_IMAGE",
        "container image reference",
        "token",
        default=DEFAULT_IMAGE,
        advanced=True,
        prompt="Expert: which container image to start",
    ),
    KeySpec(
        "LAUNCH_DIR",
        "folder holding the generated run.sh and its config/ " "startup files",
        "path",
        default=DEFAULT_CONTAINER_LAUNCH_DIR,
        prompt="Folder for your container run.sh and startup files",
    ),
    KeySpec(
        "HOST_MODELS_ROOT",
        "host directory mounted read-only at /models",
        "path",
        prompt="Host folder holding your downloaded models "
        "(mounted read-only at /models)",
    ),
    KeySpec(
        "HOST_CACHE_BASE",
        "writable host directory mounted at /cache",
        "path",
        prompt="Host folder for the compiled and runtime caches " "(mounted at /cache)",
    ),
    KeySpec(
        "HOST_NIXL_STORAGE_BASE",
        "writable host directory at /nixl",
        "path",
        prompt="Host folder for the persistent NIXL cache on disk "
        "(mounted at /nixl; unused when the disk tier is off)",
    ),
    KeySpec(
        "USER_ID",
        "numeric UID that owns the writable directories",
        "int",
        default="1000",
        advanced=True,
        prompt="Runtime UID (numeric owner of the writable directories)",
    ),
    KeySpec(
        "GROUP_ID",
        "numeric GID that owns the writable directories",
        "int",
        default="1000",
        advanced=True,
        prompt="Runtime GID (numeric owner of the writable directories)",
    ),
    KeySpec(
        "NVIDIA_GPU",
        "GPU index or UUID the container reserves, or a comma-separated list "
        "of them for a multi-rank launch (e.g. 0,1)",
        "gpu",
        default="0",
        prompt="GPU index or UUID (or a list, e.g. 0,1)",
    ),
    KeySpec(
        "PENNYROYAL_PORT",
        "host API port",
        "port",
        default="8001",
        prompt="Host API port",
    ),
)

# Keys whose names exist only for the entry point: the recipe or the generated
# launch file gets the equivalent value instead.
SHELL_ONLY_KEYS = ("COMPOSE_FILE", "GPU", "VENV_PATH", "LAUNCH_DIR")
KEY_SPECS = {spec.name: spec for spec in SHARED_KEYS}


def specs_for(mode: str) -> dict[str, KeySpec]:
    """Managed keys for a mode: shared keys plus the mode's own keys."""
    if mode not in MODES:
        raise ConfigError(f"unknown mode: {mode}")
    specs = dict(KEY_SPECS)
    for spec in (NATIVE_KEYS if mode == "native" else CONTAINER_KEYS):
        specs[spec.name] = spec
    return specs


# --------------------------------------------------------------------------
# .env-style parsing and serialization (no eval, no shell, no interpolation)
# --------------------------------------------------------------------------


def parse_env_text(text: str, source: str = "<config>") -> dict[str, str]:
    """Parse KEY=value lines verbatim; quoted values stay literal."""
    values: dict[str, str] = {}
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, value = line.partition("=")
        key = key.strip()
        # The line and the key are not repeated in either refusal: the line an
        # operator pasted into the file may be a credential with its '=' left off,
        # and a credential can sit on the left of the '=' too, while these messages
        # are printed on a terminal, written to a log and quoted back in an issue.
        # The source, the 1-based line number and the reason are what to act on.
        if not sep or not key:
            raise ConfigError(f"{source}:{number}: expected KEY=value")
        if not _KEY_RE.match(key):
            raise ConfigError(f"{source}:{number}: invalid key")
        if key in values:
            # A repeated key is already a name this parser accepted, so it is safe
            # to say which one.
            raise ConfigError(f"{source}:{number}: duplicate key: {key}")
        values[key] = _unquote(value.strip(), f"{source}:{number}")
    return values


def _unquote(value: str, location: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        body = value[1:-1]
        if value[0] == "'":
            # Compose keeps single-quoted values literal; we match it exactly.
            return body
        return (
            body.replace('\\"', '"')
            .replace("\\$", "$")
            .replace("$$", "$")
            .replace("\\\\", "\\")
        )
    comment = _SPECIAL_COMMENT_RE.search(value)
    if comment:
        value = value[: comment.start()]
    return value.strip()


def quote_value(value: str) -> str:
    """Quote for the saved file so Docker Compose and we read the same value.

    Single quotes are literal in both readers. When the value contains an
    apostrophe we use double quotes with the escapes Compose itself honours:
    \\" for a quote, \\ and $$ for a literal backslash and dollar sign, so no
    interpolation happens in either reader. Plain values stay unquoted.
    """
    if value == "":
        return ""
    if re.search(r"[ \t#\"'`$\\|;&<>()]", value):
        if "'" not in value:
            return f"'{value}'"
        escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("$", "$$")
        return f'"{escaped}"'
    return value


def quote_command_arg(value: str) -> str:
    """Quote for the commands we print. Display only; we never eval them."""
    return shlex.quote(value)


def serialize_env(
    sections: list[tuple[str, list[tuple[str, str]]]], header: tuple[str, ...] = ()
) -> str:
    lines: list[str] = list(header)
    for title, entries in sections:
        if not entries:
            continue
        if title:
            lines.extend(["", f"# {title}"])
        for key, value in entries:
            lines.append(f"{key}={quote_value(value)}")
    return "\n".join(lines) + "\n"


def read_env_file(path: Path) -> dict[str, str]:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    return parse_env_text(text, str(path))


def save_stamp() -> str:
    """Local timestamp (sortable, filename-safe) naming one save's outputs."""
    return datetime.now().strftime("%Y%m%dT%H%M%S")


# What one generated save suffix looks like at the end of a name: the
# timestamp and the optional collision counter timestamped_new_path appends.
# Rerunning against the file/folder just saved (the wizard feeds its own
# output and the saved LAUNCH_DIR straight back in) strips this tail first, so
# a name carries ONE generated timestamp on its stable basename instead of
# stacking suffixes toward ENAMETOOLONG. No registry decides this.
_GENERATED_TAIL_RE = re.compile(r"-\d{8}T\d{6}(?:-\d+)?$")


def timestamped_new_path(path: Path, stamp: str, directory: bool = False) -> Path:
    """An unused path beside `path`, named after `stamp`, for a save's output.

    ``pennyroyal.env`` becomes ``pennyroyal-20261006T072130.env`` next to it;
    a launch folder becomes ``...-20261006T072130``. A name that already ends
    in one generated suffix (the previous save's output or its saved
    LAUNCH_DIR) is reduced to its stable basename first, so re-saving onto
    its own output never stacks timestamps. Repeated saves inside one second
    (or an operator-made file of the same name) step to ``-2``, ``-3``, ... so
    every save owns its own fresh output and nothing previous is ever reused.
    Nothing is created here; create_new_files has the final word, and a name
    that appears in the meantime is refused, never replaced.
    """
    path = Path(path)
    if directory:
        stem, suffix = _GENERATED_TAIL_RE.sub("", path.name), ""
    else:
        stem = _GENERATED_TAIL_RE.sub("", path.stem)
        suffix = path.suffix or ".env"
    base = f"{stem}-{stamp}"
    candidate = path.parent / f"{base}{suffix}"
    number = 1
    while candidate.exists():
        number += 1
        if number > 999:
            raise ConfigError(f"cannot find a free new name beside {path}")
        candidate = path.parent / f"{base}-{number}{suffix}"
    return candidate


def create_new_files(
    files: list[tuple[Path, str]], private: tuple[Path, ...] = ()
) -> list[Path]:
    """Create every (path, content) as a brand-new file, or leave nothing behind.

    A save touches only its own fresh paths: a destination that already exists
    is a refusal, not an overwrite, so a previous file is never even opened for
    writing. Each file is created with O_EXCL, written and fsynced; a create or
    write failure (a full disk, a vanished folder) deletes exactly the files -
    and the folders - this call made, then reports the reason. There is no
    staging, journal or backup: the only rollback is deleting what this call
    itself created. A path named in `private` is created 0600, a new .sh
    becomes 0755, anything else 0644.
    """
    paths = [Path(path) for path, _ in files]
    if len(set(paths)) != len(paths):
        raise ConfigError("this save names the same file twice")
    created: list[Path] = []
    folders: list[Path] = []
    try:
        for path, content in ((Path(path), text) for path, text in files):
            missing: list[Path] = []
            probe = path.parent
            while not probe.is_dir():
                missing.append(probe)
                probe = probe.parent
            for folder in reversed(missing):
                try:
                    folder.mkdir()
                except FileExistsError:
                    pass  # someone else made it; it is not ours to delete
                except OSError as exc:
                    # A regular file where a folder belongs, or a denied
                    # parent, reads like every other create failure here.
                    raise ConfigError(
                        f"cannot create {folder}: {exc.strerror or exc}"
                    ) from exc
                else:
                    folders.append(folder)
            if path.exists():
                raise ConfigError(f"refusing to replace {path}")
            mode = (
                0o600 if path in private else (0o755 if path.suffix == ".sh" else 0o644)
            )
            try:
                handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except OSError as exc:
                raise ConfigError(
                    f"cannot create {path}: {exc.strerror or exc}"
                ) from exc
            created.append(path)
            try:
                with os.fdopen(handle, "w", encoding="utf-8") as stream:
                    stream.write(content)
                    stream.flush()
                    os.fsync(stream.fileno())
                path.chmod(mode)
            except OSError as exc:
                raise ConfigError(
                    f"cannot write {path}: {exc.strerror or exc}"
                ) from exc
    except BaseException:
        for done in created:
            done.unlink(missing_ok=True)
        for folder in reversed(folders):
            try:
                folder.rmdir()  # empty again unless the world changed meanwhile
            except OSError:
                pass
        raise
    return paths


# --------------------------------------------------------------------------
# Per-key validation
# --------------------------------------------------------------------------


def normalize_bool(value: str) -> str:
    lowered = value.lower()
    if lowered in TRUE_VALUES:
        return "true"
    if lowered in FALSE_VALUES:
        return "false"
    return value


def validate_value(spec: KeySpec, value: str, source: str) -> str:
    """Return the normalized value, or raise. Empty always means "not set"."""
    if value == "":
        return ""
    if spec.name in MM_CACHE_KEYS and (len(value.splitlines()) > 1 or chr(0) in value):
        raise ConfigError(f"{source}: {spec.name} must not contain line breaks or NUL")
    kind = spec.kind
    if kind == "bool":
        if value.lower() not in TRUE_VALUES + FALSE_VALUES:
            raise ConfigError(
                f"{source}: {spec.name} must be true or false, got {value!r}"
            )
        return normalize_bool(value.lower())
    if kind == "choice":
        if value not in spec.choices:
            raise ConfigError(
                f"{source}: {spec.name} must be one of "
                f"{', '.join(spec.choices)}, got {value!r}"
            )
        return value
    if kind == "mm-device":
        if not _MM_DEVICE_RE.match(value):
            raise ConfigError(
                f"{source}: {spec.name} must be cpu or cuda:N, " f"got {value!r}"
            )
        return value
    if kind == "live-url":
        # No value in the refusal: an unusable destination may well be a URL with
        # the credential in it, and a refused value is not echoed anywhere else
        # either (not the summary, not the generated launch files).
        if not GRAFANA_LIVE_URL_RE.match(value):
            raise ConfigError(f"{source}: {spec.name} {GRAFANA_LIVE_URL_RULE}")
        return value
    if kind == "live-token-file":
        if len(value.splitlines()) > 1 or chr(0) in value:
            raise ConfigError(
                f"{source}: {spec.name} must not contain line breaks or NUL"
            )
        if value != value.strip():
            raise ConfigError(f"{source}: {spec.name} {SPACE_RULE}")
        # An absolute path, read as written by the runtime in its own filesystem:
        # inside a container that is the container's path, and a '~' or a relative
        # path would mean whatever the launch's working directory happens to be.
        # Again no value in the refusal, because the classic wrong value here is
        # the token itself.
        if not value.startswith("/"):
            raise ConfigError(
                f"{source}: {spec.name} {GRAFANA_LIVE_TOKEN_FILE_RULE}"
            )
        return value
    if kind == "int":
        if not _INT_RE.match(value):
            raise ConfigError(
                f"{source}: {spec.name} must be a non-negative "
                f"integer, got {value!r}"
            )
        return value
    if kind == "mib":
        # Padding is refused before the numeric rule, with the same wording the
        # shared launcher helper uses, so a saved value and an exported one fail
        # the same way.
        if value != value.strip():
            raise ConfigError(f"{source}: {spec.name} {SPACE_RULE}, got {value!r}")
        if not WHOLE_MIB_RE.match(value):
            raise ConfigError(f"{source}: {spec.name} {MIB_BUDGET_RULE}, got {value!r}")
        return value
    if kind == "positive-int":
        if not _POSITIVE_INT_RE.match(value):
            raise ConfigError(
                f"{source}: {spec.name} must be a positive " f"integer, got {value!r}"
            )
        return value
    if kind == "nonneg-number":
        if not _NUMBER_RE.match(value) or float(value) < 0:
            raise ConfigError(
                f"{source}: {spec.name} must be a number >= 0, " f"got {value!r}"
            )
        return value
    if kind == "port":
        if not _POSITIVE_INT_RE.match(value) or not 1 <= int(value) <= 65535:
            raise ConfigError(
                f"{source}: {spec.name} must be a port between 1 "
                f"and 65535, got {value!r}"
            )
        return value
    if kind == "gpu":
        # One device or an ordered list of them, in the form both launch paths
        # take: the native recipe receives it as CUDA_VISIBLE_DEVICES and the
        # generated run.sh passes it to `--gpus "device=…"` unchanged. The plan
        # check applies the same parser to an inherited value (see
        # device_selection), so a saved list and an ambient one mean the same.
        _, junk = device_selection(value)
        if junk:
            raise ConfigError(
                f"{source}: {spec.name}={value!r} names {', '.join(junk)} where a "
                f"device belongs; {DEVICE_RULE}"
            )
        return value
    if kind == "token":
        if not _TOKEN_RE.match(value):
            raise ConfigError(
                f"{source}: {spec.name} may not contain spaces, "
                f"quotes, or '$', got {value!r}"
            )
        return value
    if "\0" in value:
        raise ConfigError(f"{source}: {spec.name} contains a NUL byte")
    return value


def validate_profile(profile: str, mode: str = "native") -> str:
    """Canonical profile name; the mode is selected by the entry point."""
    name = profile.strip().removeprefix("container:")
    if name not in PROFILES:
        raise ConfigError(
            f"unknown profile {profile!r} for {mode} mode; choose "
            f"from {', '.join(PROFILES)}"
        )
    return name


def recipe_for(profile: str) -> str:
    return RECIPE_BY_PROFILE[profile]


# --------------------------------------------------------------------------
# Saved configuration + resolution
# --------------------------------------------------------------------------


@dataclass
class Issue:
    level: str  # "error" or "warn"
    message: str
    key: str = ""  # managed key this issue can be fixed by, when known
    # A deterministic refusal (a topology these settings cannot house) is not
    # something "save anyway" can settle: the setup must repair it or cancel.
    overridable: bool = True


@dataclass
class Config:
    mode: str
    profile: str
    values: dict[str, str] = field(default_factory=dict)
    unknown: dict[str, str] = field(default_factory=dict)
    path: Optional[Path] = None
    source: str = "built-in defaults"
    # Profile as written in the file, so an override can be surfaced honestly.
    file_profile: str = ""
    # Where the profile came from and the explicit CLI profile, so the printed
    # next command is the same plan that was validated, from any directory.
    profile_origin: str = ""
    cli_profile: str = ""


def default_config_path(mode: str, repo_root: Path, home: Path | None = None) -> Path:
    """Native: ~/.config/pennyroyal/pennyroyal.env.

    Container: the configurator's own saved file beside the native one. The
    generated launch files carry the resolved settings themselves, so nothing
    has to read this file when the container starts.
    """
    if mode == "native":
        return (home or Path.home()) / NATIVE_CONFIG_RELPATH
    return (home or Path.home()) / CONTAINER_CONFIG_RELPATH


def discover_config_path(
    mode: str, environ: dict[str, str], repo_root: Path, explicit: Optional[Path] = None
) -> tuple[Path, str]:
    """--config wins, then PENNYROYAL_CONFIG, then the per-mode default."""
    if explicit is not None:
        return Path(explicit), "--config"
    from_env = environ.get("PENNYROYAL_CONFIG", "").strip()
    if from_env:
        return Path(from_env), "PENNYROYAL_CONFIG"
    return default_config_path(mode, repo_root), "default location"


def config_from_text(
    mode: str, text: str, path: Optional[Path] = None, source: str = "saved file"
) -> Config:
    """Validate one KEY=value body into a Config, the way a saved file is read.

    load_config defers here for the bytes on disk. The beta configurator calls
    this with the exact text it is about to write, so the settings it validates,
    the launch files it generates from them and the file a later launch reloads
    are one resolution of the same text: a knob the body omits is omitted in the
    generated launch too, never rendered from a half-answered wizard value.
    """
    specs = specs_for(mode)
    values: dict[str, str] = {}
    unknown: dict[str, str] = {}
    saved = parse_env_text(text, source)
    profile = saved.pop(PROFILE_KEY, "")
    file_profile = profile
    for name, value in saved.items():
        spec = specs.get(name)
        if spec is None:
            unknown[name] = value
            continue
        values[name] = validate_value(spec, value, source)
    return Config(
        mode=mode,
        profile=validate_profile(profile or default_profile(mode), mode),
        values=values,
        unknown=unknown,
        path=path,
        source=source,
        file_profile=file_profile,
        profile_origin="saved file" if file_profile else "",
    )


def load_config(
    mode: str, path: Optional[Path], environ: dict[str, str], repo_root: Path
) -> Config:
    """Read one saved file; a missing file falls back to defaults, no error."""
    used: Optional[Path] = None
    if path is None:
        config = config_from_text(mode, "", None, "built-in defaults")
    else:
        # Resolve once, at load: relative --config and PENNYROYAL_CONFIG values
        # stay meaningful from any directory, and the paths we print and hand to
        # the launch are the file that was actually read.
        used = Path(path).expanduser().absolute()
        if used.exists() and not used.is_file():
            raise ConfigError(f"config path is not a file: {used}")
        if used.is_file():
            config = config_from_text(mode, used.read_text(), used, str(used))
        else:
            config = config_from_text(
                mode, "", used, f"built-in defaults ({used} does not exist yet)"
            )
    if not config.file_profile:
        ambient = environ.get(PROFILE_KEY, "").strip()
        if ambient:
            config.profile = validate_profile(ambient, mode)
            config.profile_origin = f"{PROFILE_KEY} environment"
            config.source = f"{config.source} + {PROFILE_KEY} environment"
    return config


def default_profile(mode: str) -> str:
    """Newly generated setups start on the maintained native-MTP FR-Spec
    profile; next-dflash2 stays fully selectable as an opt-in and saved files
    keep theirs."""
    return "next"


@dataclass
class Resolved:
    value: str
    origin: str  # "saved file", "inherited environment", or "utility default"


def resolve(config: Config, environ: dict[str, str], name: str) -> Resolved:
    """Documented precedence for one key.

    A key saved empty is a decision, not an absence: it always wins over the
    inherited environment. For a key the utility documents a default for, the
    blank resets to that default, because a plain saved blank can reach code
    that reads the variable directly (the runtime's EnvStr-style scalars do
    not fall back on an empty value the way the shell's ${VAR:-default} does);
    for a key with no utility default (the recipe-owned capacity knobs), the
    blank is exported as the empty string so the recipe's own ${VAR:-...}
    fallback fires. Only a key the file does not mention at all keeps the
    inherited value. config.values keeps the raw blank either way.

    """
    if name in config.values:
        saved = config.values[name]
        if saved != "":
            return Resolved(saved, "saved file")
        blank_spec = specs_for(config.mode).get(name)
        if blank_spec is not None and blank_spec.default:
            return Resolved(
                blank_spec.default,
                f"saved blank: reset to documented default " f"{blank_spec.default!r}",
            )
        return Resolved("", "saved file (blank: inherited value suppressed)")
    if name == "GPU":
        # The native recipes take CUDA_VISIBLE_DEVICES; accept either spelling
        # so an existing shell export keeps working without saving it twice.
        for alias in ("GPU", "NVIDIA_GPU", "CUDA_VISIBLE_DEVICES"):
            ambient = environ.get(alias, "").strip()
            if ambient:
                return Resolved(ambient, "inherited environment")
    else:
        ambient = environ.get(name, "").strip()
        if ambient:
            return Resolved(ambient, "inherited environment")
    spec = specs_for(config.mode).get(name)
    if spec is not None and spec.default:
        return Resolved(spec.default, "utility default")
    return Resolved("", "not set")


@dataclass
class Plan:
    config: Config
    env: dict[str, str]
    argv: list[str]
    origins: dict[str, str] = field(default_factory=dict)
    issues: list[Issue] = field(default_factory=list)
    summary: list[str] = field(default_factory=list)
    next_command: str = ""
    repo_root: Optional[Path] = None
    # For the container: resolved values that must override the ambient shell.
    forced_env: dict[str, str] = field(default_factory=dict)
    # Where the generated container launch files live (container mode only).
    launch_dir: Optional[Path] = None

    @property
    def errors(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.level == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.level == "warn"]


def _expand(value: str, repo_root: Path) -> str:
    if not value:
        return value
    expanded = os.path.expanduser(value)
    if not os.path.isabs(expanded):
        expanded = str(Path(repo_root) / expanded)
    return os.path.normpath(expanded)


def describe_path_state(
    path: Path, writable: bool = False, readable: bool = False
) -> str:
    """Classify a path so 'not created yet' is distinguishable from invalid."""
    path = Path(path)
    if not str(path):
        return "not-set"
    if not path.exists():
        # 'missing-creatable' means mkdir -p by this user would fix it; plain
        # 'missing' means something is in the way (or the root is not ours).
        parent = path.parent
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        if path.is_absolute() and parent.is_dir() and os.access(parent, os.W_OK):
            return "missing-creatable"
        return "missing"
    if not path.is_dir():
        return "not-a-directory"
    if writable and not os.access(path, os.W_OK):
        return "not-writable"
    if readable and not os.access(path, os.R_OK):
        return "not-readable"
    return "ok"


def _check_root(
    plan: Plan, name: str, path: str, writable: bool, runtime_identity: str = ""
) -> str:
    """Validate a configured directory and name the concrete next step.

    A writable cache must accept writes from the identity that will actually
    run the workload: the configured container USER_ID/GROUP_ID, or this
    account when launching natively. os.access() only speaks for the current
    user, so when that identity differs we report the exact assumption instead
    of falsely approving or rejecting it. We never chown, sudo, mkdir, or
    delete anything here; ownership changes are the operator's own action.
    """
    state = describe_path_state(Path(path), writable=writable, readable=not writable)
    if state == "missing-creatable":
        plan.issues.append(
            Issue(
                "warn",
                f"{name} does not exist yet; create it "
                f"with: mkdir -p {quote_command_arg(path)} "
                f"(as the identity that must write it)",
                key=name,
            )
        )
    elif state == "not-writable":
        owner = _safe_owner(path)
        plan.issues.append(
            Issue(
                "error",
                f"{name} is not writable by this account: {path} (owned by {owner}). "
                "The runtime identity that writes it must own it; we never chown or "
                "sudo, so adjust ownership yourself and rerun --check.",
                key=name,
            )
        )
    elif state == "not-readable":
        plan.issues.append(
            Issue(
                "error", f"{name} is not readable by this " f"account: {path}", key=name
            )
        )
    elif state != "ok":
        plan.issues.append(
            Issue("error", f"{name} is unusable ({state}): {path}", key=name)
        )
    elif state == "ok" and runtime_identity and not _running_as(runtime_identity):
        plan.issues.append(
            Issue(
                "warn",
                f"{name} ({path}) is writable by this account, but the configured "
                f"container runtime identity is {runtime_identity} "
                f"(directory owner {_safe_owner(path)}). This check cannot "
                f"verify that identity's access; {name} must be owned or "
                f"group-writable by it. No chown or sudo is performed here.",
                key=name,
            )
        )
    return state


def _safe_owner(path: str) -> str:
    try:
        return path_owner(path)
    except OSError:
        return "unknown"


def _running_as(identity: str) -> bool:
    """True when the current process already is that numeric identity."""
    uid, _, gid = identity.partition(":")
    return (
        uid.isdigit()
        and int(uid) == os.getuid()
        and gid.isdigit()
        and int(gid) in os.getgroups()
    )


def _runtime_identity(plan: Plan) -> str:
    if plan.config.mode != "container":
        return ""
    return f"{plan.env.get('USER_ID', '1000')}:" f"{plan.env.get('GROUP_ID', '1000')}"


def path_owner(path: str) -> str:
    import grp
    import pwd

    info = os.stat(path)
    try:
        user = pwd.getpwuid(info.st_uid).pw_name
    except KeyError:
        user = str(info.st_uid)
    try:
        group = grp.getgrgid(info.st_gid).gr_name
    except KeyError:
        group = str(info.st_gid)
    return f"{user}:{group}"


def inspect_architecture(path: Path) -> tuple[tuple[str, ...], Optional[str]]:
    """Read identity metadata from config.json only; never hash or load weights.

    Collects architectures, model_type, and text_config.model_type — the three
    fields the qualified checkpoints actually carry.
    """
    config = Path(path) / "config.json"
    if not config.is_file():
        return (), "config.json is missing"
    try:
        payload = json.loads(config.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return (), f"config.json could not be parsed ({exc})"
    found: list[str] = []
    architectures = payload.get("architectures")
    if isinstance(architectures, list):
        found.extend(item for item in architectures if isinstance(item, str))
    for key in ("model_type",):
        value = payload.get(key)
        if isinstance(value, str):
            found.append(value)
    text_config = payload.get("text_config")
    if isinstance(text_config, dict):
        value = text_config.get("model_type")
        if isinstance(value, str):
            found.append(value)
    return tuple(found), None


def architecture_issue(profile: str, role: str, path: Path) -> Optional[Issue]:
    names, note = inspect_architecture(path)
    if note:
        return Issue("warn", f"{role} {path}: {note}", key=_role_key(role))
    if not names:
        return None
    recognised = {
        candidate
        for candidate, known in MODEL_METADATA.items()
        for name in names
        if name in known
    }
    if not recognised:
        return None  # Unknown but supported custom checkpoint: the recipe decides.
    family = PROFILE_FAMILY[profile]
    if recognised == {family}:
        return None
    if len(recognised) == 1:
        found = next(iter(recognised))
        return Issue(
            "error",
            f"{role} {path} is a '{found}' checkpoint "
            f"({', '.join(names)}) but the selected profile is "
            f"'{profile}'; this is a clear mixup, not a custom quant. "
            "Fix the profile or the path.",
            key=_role_key(role),
        )
    return Issue(
        "warn",
        f"{role} {path}: metadata {', '.join(names)} is "
        f"ambiguous for the '{profile}' profile.",
    )


def _role_key(role: str) -> str:
    return "TARGET_MODEL" if role == "target" else "DRAFT_MODEL"


def _adopt(
    plan: Plan,
    config: Config,
    environ: dict[str, str],
    name: str,
    export_as: Optional[str] = None,
    expand: Optional[Path] = None,
) -> str:
    resolved = resolve(config, environ, name)
    plan.origins[name] = resolved.origin
    value = resolved.value
    if expand is not None:
        value = _expand(value, expand)
    # Explicitly saved values export even when empty; unset keys export nothing
    # and keep the environment the recipe already inherited. Blank therefore
    # suppresses an ambient value without ever unsetting keys we do not own.
    saved_explicit = value != "" or name in config.values
    if saved_explicit and (export_as is not None or name not in SHELL_ONLY_KEYS):
        plan.env[export_as or name] = value
    return value


def build_plan(
    mode: str,
    config: Config,
    environ: dict[str, str],
    repo_root: Optional[Path] = None,
    *,
    check_mounted_cache: bool = True,
    adopt_generated: bool = True,
) -> Plan:
    """One plan over the settings a launch will use.

    `adopt_generated` is false while the beta configurator is validating a save it
    has not written yet: an existing folder's frozen values describe the launch
    that folder will start, not the proposal, and letting them answer for the
    proposal could approve a set that cannot start.
    """
    if mode != config.mode:
        raise ConfigError(f"config mode mismatch: {mode} != {config.mode}")
    if mode == "native":
        return _plan_native(config, environ, repo_root)
    return _plan_container(
        config, environ, repo_root, check_mounted_cache, adopt_generated
    )


def _profile_line(config: Config) -> str:
    line = f"profile: {config.profile} ({PROFILE_LABEL[config.profile]})"
    if config.file_profile and config.file_profile != config.profile:
        line += (
            f" [overridden for this run; {config.path} saves " f"{config.file_profile}]"
        )
    elif config.profile_origin in (f"{PROFILE_KEY} environment", "utility default"):
        line += f" [from {config.profile_origin}]"
    return line


def _plan_native(
    config: Config, environ: dict[str, str], repo_root: Optional[Path]
) -> Plan:
    plan = Plan(config=config, env={}, argv=[])
    root_value = resolve(config, environ, "REPO_ROOT")
    plan.origins["REPO_ROOT"] = root_value.origin
    root = Path(_expand(root_value.value or str(discover_repo_root()), Path.cwd()))
    plan.repo_root = root
    recipe = root / RECIPE_DIR_RELPATH / recipe_for(config.profile)

    venv = _adopt(plan, config, environ, "VENV_PATH", expand=root)
    sglang_exe = resolve(config, environ, "SGLANG_EXE").value
    if not sglang_exe:
        sglang_exe = str(Path(venv or root / ".venv") / "bin" / "sglang")
    sglang_exe = _expand(sglang_exe, root)
    python_exe = resolve(config, environ, "PYTHON").value
    python_exe = _expand(python_exe or str(Path(sglang_exe).parent / "python"), root)
    plan.env["REPO_ROOT"] = str(root)
    plan.env["SGLANG_EXE"] = sglang_exe
    plan.env["PYTHON"] = python_exe

    cache_base = _adopt(plan, config, environ, "CACHE_BASE", expand=root)
    cache_base = cache_base or _expand(DEFAULT_NATIVE_CACHE_BASE, root)
    plan.env["CACHE_BASE"] = cache_base
    nixl_base = _adopt(plan, config, environ, "NIXL_STORAGE_BASE", expand=root)
    nixl_base = nixl_base or _expand(DEFAULT_NATIVE_NIXL_BASE, root)
    plan.env["NIXL_STORAGE_BASE"] = nixl_base

    target = _expand(_adopt(plan, config, environ, "TARGET_MODEL", expand=root), root)
    draft = _expand(_adopt(plan, config, environ, "DRAFT_MODEL", expand=root), root)
    for name in (
        "PENNY_PLE_BACKEND",
        "PENNY_PLE_NVME_MODEL",
        "SGLANG_SM120_ONLINE_MXFP8",
        "SGLANG_MM_PREPROCESS_DEVICE",
        "SGLANG_FORWARD_UNKNOWN_TOOLS",
        MM_CACHE_DIR_KEY,
        MM_CACHE_SIZE_KEY,
        "MAX_RUNNING_REQUESTS",
        "MAX_MAMBA_CACHE_SIZE",
        "MAX_TOTAL_TOKENS",
        "SGLANG_HICACHE_NIXL_MAX_CACHE_GB",
        "PENNY_HICACHE_SIZE_GB",
        "SGLANG_HICACHE_TORCH_PINNED_ALLOC",
        "PENNY_BUILD_JOBS",
        "NIXL_PREFIX",
        "NIXL",
        "TP_SIZE",
        MTP_POLICY_KEY,
        GRAFANA_LIVE_URL_KEY,
        GRAFANA_LIVE_TOKEN_FILE_KEY,
    ):
        _adopt(plan, config, environ, name)
    gpu = _adopt(plan, config, environ, "GPU") or "0"
    plan.env["CUDA_VISIBLE_DEVICES"] = gpu
    for name, value in config.unknown.items():
        plan.env[name] = value

    if not root.is_dir():
        plan.issues.append(
            Issue("error", f"REPO_ROOT is not a directory: {root}", key="REPO_ROOT")
        )
    for label, path in (("sglang", sglang_exe), ("python", python_exe)):
        if not Path(path).is_file() or not os.access(path, os.X_OK):
            issuesource = plan.origins.get("VENV_PATH", "default")
            plan.issues.append(
                Issue(
                    "error",
                    f"{label} is not an executable " f"({issuesource}): {path}",
                    key="VENV_PATH",
                )
            )
    if not recipe.is_file():
        plan.issues.append(Issue("error", f"recipe is missing: {recipe}"))
    if not target:
        plan.issues.append(
            Issue(
                "error",
                "TARGET_MODEL is not set; add it to the "
                "config or run ./configure-penny",
                key="TARGET_MODEL",
            )
        )
    elif not Path(target).is_dir():
        plan.issues.append(
            Issue(
                "error",
                f"target model directory is missing: " f"{target}",
                key="TARGET_MODEL",
            )
        )
    else:
        issue = architecture_issue(config.profile, "target", Path(target))
        if issue:
            plan.issues.append(issue)
    if config.profile in DRAFT_PROFILES:
        if not draft:
            plan.issues.append(
                Issue(
                    "error",
                    f"profile {config.profile} needs DRAFT_MODEL "
                    "(the DFlash2 checkpoint)",
                    key="DRAFT_MODEL",
                )
            )
        elif not Path(draft).is_dir():
            plan.issues.append(
                Issue(
                    "error",
                    f"draft model directory is missing: " f"{draft}",
                    key="DRAFT_MODEL",
                )
            )
        else:
            issue = architecture_issue(config.profile, "draft", Path(draft))
            if issue:
                plan.issues.append(issue)
    # Use the resolved values, not raw sources: a saved blank suppression must
    # count as empty here too, exactly as it does for the recipe environment.
    if plan.env.get("PENNY_PLE_BACKEND", "").strip() == "nvme":
        if not plan.env.get("PENNY_PLE_NVME_MODEL", "").strip():
            plan.issues.append(
                Issue(
                    "error",
                    "PENNY_PLE_BACKEND=nvme needs " "PENNY_PLE_NVME_MODEL",
                    key="PENNY_PLE_NVME_MODEL",
                )
            )
    _check_root(
        plan,
        "CACHE_BASE",
        cache_base,
        writable=True,
        runtime_identity=_runtime_identity(plan),
    )
    disk_tier = plan.env.get("NIXL", "on")
    _profile_pinned_issues(plan)
    _topology_issues(plan, environ)
    _mm_preprocess_cache_issues(plan, environ)
    _grafana_live_issues(plan)
    # With the disk tier off the recipe needs no NIXL root at all, so a missing
    # or unwritable one must not hold the launch up (and nothing is deleted).
    if disk_tier == "on":
        _check_root(
            plan,
            "NIXL_STORAGE_BASE",
            nixl_base,
            writable=True,
            runtime_identity=_runtime_identity(plan),
        )

    plan.argv = [str(recipe)]
    plan.summary = [
        "mode: native",
        _profile_line(config),
        f"config: {config.source}",
        f"recipe: {recipe}",
        f"runtime: {sglang_exe}",
        f"target: {target or 'not set'} ({plan.origins.get('TARGET_MODEL', 'not set')})",
        f"draft: {draft or 'not used by this profile'}",
        f"cache root: {cache_base}",
        _disk_tier_line(disk_tier, nixl_base),
        f"GPU: {gpu}",
        _hicache_size_line(plan.env.get("PENNY_HICACHE_SIZE_GB", ""), config.profile),
        _mm_preprocess_cache_line(plan),
        _grafana_live_line(plan),
    ]
    # The width policy is a setting of the native-MTP profiles only, so the
    # DFlash2 summaries keep saying what they said before, and what they say for
    # a policy nobody chose is the default for the ranks this launch names.
    policy_line = _mtp_policy_line(
        plan.env.get(MTP_POLICY_KEY, ""),
        config.profile,
        plan.origins.get(MTP_POLICY_KEY, ""),
        _tp_ranks(plan)[1],
    )
    if policy_line:
        plan.summary.append(policy_line)
    # A budget says nothing about a tier that is switched off.
    if disk_tier == "on":
        plan.summary.append(
            _nixl_budget_line(plan.env.get("SGLANG_HICACHE_NIXL_MAX_CACHE_GB", "0"))
        )
    launcher = root / "run-penny"
    # The printed command has to reload exactly this plan from anywhere, so it
    # names the resolved file that was actually read (wizard or CLI, explicit
    # or discovered) plus any profile override the caller asked for.
    args = [str(launcher)]
    if config.path is not None:
        args += ["--config", str(config.path)]
    if config.cli_profile:
        args += ["--profile", config.cli_profile]
    plan.next_command = " ".join(quote_command_arg(arg) for arg in args)
    return plan


def _disk_tier_line(nixl: str, root: str) -> str:
    """Say what the disk tier does for this launch, without implying a budget.

    Turning the tier off is not the same as a 0 (unlimited) budget: the GPU
    radix cache, the host-RAM HiCache tier, the model and the speculation
    settings all stay exactly as they are, and no cached data is removed.
    """
    if nixl == "off":
        return (
            "NIXL disk tier: off; no NIXL root, config or namespace is "
            "needed and nothing is deleted (GPU radix cache and host-RAM "
            "HiCache stay on)"
        )
    return f"NIXL disk tier: on ({root})"


def _profile_pinned_issues(plan: Plan) -> None:
    """Name a saved setting the selected profile's recipe cannot honour.

    The 27b recipe fixes its own capacity, TP and PLE placement in the launch
    line, so an operator choice there would be accepted, forwarded and then
    silently dropped by the server: the recipe's literal is what runs. Saying so
    is the fail-loud rule this project already uses for unsupported paths, and
    it never invents tuning the qualified profile does not have. A blank (or an
    unset key) keeps meaning 'the recipe decides' and stays silent.
    """
    pinned = PROFILE_PINNED_KEYS.get(plan.config.profile, {})
    for name, value in sorted(pinned.items()):
        chosen = (plan.env.get(name) or "").strip()
        if not chosen:
            continue
        if value is None:
            plan.issues.append(
                Issue(
                    "error",
                    f"{name}={chosen} is not a setting of the "
                    f"{plan.config.profile} profile: its recipe has no "
                    f"{name.replace('_', ' ').lower()} knob at all; leave it unset "
                    "for this profile",
                    key=name,
                )
            )
            continue
        if chosen != value:
            plan.issues.append(
                Issue(
                    "error",
                    f"{name}={chosen} is not a setting of the "
                    f"{plan.config.profile} profile: that recipe is qualified and "
                    f"launches with {name}={value}; leave it unset (or use "
                    f"{value}) rather than run on a value the recipe ignores",
                    key=name,
                )
            )


# A device selection is the list the launchers themselves take: CUDA device
# indices and GPU/MIG instance identifiers, comma-separated, in the order the
# launch should receive them (CUDA matches a unique UUID prefix, so an
# abbreviated UUID stays a valid id). Nothing here resolves an id to a physical
# card or looks at hardware, so a saved value and an inherited one are read by
# one parser.
_GPU_INDEX_RE = re.compile(r"^[0-9]+$")
_GPU_ID_RE = re.compile(r"^(?:GPU|MIG)-[0-9A-Za-z][0-9A-Za-z/:_-]*$")
DEVICE_RULE = (
    "each device is an index (0, 1) or a UUID (GPU-…), named once and "
    "comma-separated (for example 0,1)"
)


def device_selection(value: str) -> tuple[list[str], list[str]]:
    """The device ids a selection names, in order, and the members that are junk.

    Numeric ids are canonicalised textually (`007` is index 7 and `0,00` names
    one card twice) without converting an arbitrarily long digit string, and a
    UUID stays opaque. A member that is neither form is junk and proves no
    device at all, which is what an inherited value needs: that route never
    passed the saved-file validator, and `0,,1` names two cards and a nothing.
    """
    ids: list[str] = []
    junk: list[str] = []
    for item in value.split(","):
        if _GPU_INDEX_RE.match(item):
            ids.append(item.lstrip("0") or "0")
        elif _GPU_ID_RE.match(item):
            ids.append(item)
        else:
            junk.append(repr(item))
    return ids, junk


PACKED_MOE_RUNNER = "flashinfer_sm12x_nvfp4_penny"
MOE_RUNNER_KEY = "PENNY_MOE_RUNNER_BACKEND"
# profile -> the ranks whose recipe can serve packed expert block scales at all:
# qfn-execution.sh refuses packed above TP1, and serve-flash-next.sh runs the
# CUTLASS runner. A profile absent here never reads the selector, so this
# preflight says nothing about it and stays out of backend selection generally.
PACKED_SCALES_RANKS = {"next": (1,), "next-plain": ()}


def _device_count_issue(
    plan: Plan,
    key: str,
    listed: str,
    native: bool,
    tp: int,
    required: int,
    sidecar: str,
) -> None:
    """Report how this device list reads, and how many devices it proves.

    The list is only evidence when every member is a device id named once. A
    repeated id is one card asked for twice, which the CUDA visibility parser
    refuses outright; natively, an index mixed with a UUID truncates to the
    leading indices, so that list cannot show a multi-rank launch its ranks.
    Docker device ids keep their own meaning, and a list too narrow for the
    ranks is the separate, ordinary complaint.
    """
    route = (
        "the native launcher exports this list as CUDA_VISIBLE_DEVICES"
        if native
        else "the generated run.sh reserves exactly this list with " "--gpus device=…"
    )
    example = "0,1" if required < 3 else "0,1,2"
    ids, junk = device_selection(listed)
    problems = []
    if junk:
        problems.append(f"names {', '.join(junk)} where a device belongs")
    repeated = sorted({item for item in ids if ids.count(item) > 1})
    if repeated:
        problems.append(
            f"names {', '.join(repeated)} twice, which is one card asked for twice"
        )
    kinds = {"index" if _GPU_INDEX_RE.match(item) else "uuid" for item in ids}
    if native and len(kinds) == 2:
        problems.append(
            "mixes indices with UUIDs, which the CUDA visibility parser truncates "
            "to the leading indices"
        )
    # An abbreviation and a longer id it is the start of cannot be two cards: one
    # of them names a prefix, so the list identifies a single device (or none) and
    # cannot show a two-rank launch its ranks. Independent abbreviations, and
    # Docker's own device ids, are untouched.
    uuids = [item for item in ids if not _GPU_INDEX_RE.match(item)]
    prefixes = sorted(
        {
            short
            for short in uuids
            for long in uuids
            if long != short and long.startswith(short)
        }
    )
    if native and prefixes:
        problems.append(
            f"names {', '.join(prefixes)} as the start of another id in the list, "
            "which cannot identify a second card"
        )
    if problems:
        plan.issues.append(
            Issue(
                "error",
                f"{key}={listed} {', '.join(problems)}. Name each device once, as "
                f"an index or a UUID, in the order the launch should receive them "
                f"(for example {example}): {route}.",
                key=key,
                overridable=False,
            )
        )
        return
    if len(dict.fromkeys(ids)) < required:
        plan.issues.append(
            Issue(
                "error",
                f"TP_SIZE={tp} needs {required} distinct GPU device(s){sidecar}, "
                f"but {key}={listed or 'nothing'} names {len(set(ids))}. Name each "
                f"device once in {key}, in the order the launch should receive them "
                f"(for example {example}): {route}. Or lower TP_SIZE.",
                key=key,
                overridable=False,
            )
        )


def _packed_scales_issue(plan: Plan, environ: dict[str, str], tp: int) -> None:
    """Refuse packed expert scales on a topology that cannot carry them."""
    ranks = PACKED_SCALES_RANKS.get(plan.config.profile)
    saved = plan.env.get(MOE_RUNNER_KEY)
    chosen = (saved if saved is not None else environ.get(MOE_RUNNER_KEY, "")).strip()
    # The value the launch will really see: what an existing generated folder
    # froze or the settings save outranks the caller's shell, and only a key
    # neither states is inherited. A blank is the explicit "the recipe decides",
    # refused here exactly as it is on the launch line.
    if ranks is None or chosen != PACKED_MOE_RUNNER or tp in ranks:
        return
    origin = plan.origins.get(MOE_RUNNER_KEY, "") if saved is not None else ""
    if origin == "generated launch files":
        fix = (
            f"the generated run.sh freezes it: re-save the setup naming the "
            f"model's default scales, or delete that -e line in "
            f"{plan.launch_dir / 'run.sh'}"
        )
    elif origin == "inherited by the generated launcher":
        fix = (
            f"run.sh forwards it from your shell: unset {MOE_RUNNER_KEY}, or lower "
            f"TP_SIZE (a value in the settings file reaches this folder only when "
            f"it is regenerated)"
        )
    elif saved is not None and (
        origin.startswith("saved") or MOE_RUNNER_KEY in plan.config.unknown
    ):
        fix = (
            f"it is saved in {plan.config.path or 'the settings file'}: delete or "
            f"blank that line"
        )
    else:
        fix = (
            f"it is inherited from your shell: unset {MOE_RUNNER_KEY}, or save it "
            f"blank so the recipe decides"
        )
    if plan.config.profile == "next":
        message = (
            f"{MOE_RUNNER_KEY}={PACKED_MOE_RUNNER} asks for packed expert block "
            f"scales, and packed scales are single-rank: the layout and its scratch "
            f"are built for unsharded experts, so the recipe refuses them at {tp} "
            f"ranks rather than serve the model's default scales to an operator who "
            f"asked to pack. At TP_SIZE=2 an unset or blank selector selects those "
            f"default scales (flashinfer_sm12x_nvfp4), and flashinfer_cutlass is "
            f"the optional CUTLASS control. To keep {tp} ranks, {fix}; to pack, "
            f"lower TP_SIZE to 1."
        )
        issue_key = "TP_SIZE"
    else:
        message = (
            f"{MOE_RUNNER_KEY}={PACKED_MOE_RUNNER} asks for packed expert block "
            f"scales, and the {plan.config.profile} recipe runs the CUTLASS runner: "
            f"it has no SM12x target to pack at any TP_SIZE, so it refuses the name "
            f"rather than ignore it. To clear the request, {fix}; to pack at all, "
            f"choose the next profile."
        )
        issue_key = ""
    plan.issues.append(Issue("error", message, key=issue_key, overridable=False))


def _tp_ranks(plan: Plan) -> tuple[str, int]:
    """The TP_SIZE text this launch uses and the ranks it says (0 when invalid).

    The one reading of the setting the topology refusals and the width-policy
    summary share: a recipe that pins its own TP1 is not moved by a saved
    TP_SIZE, an unset or blank selector is the recipe's qualified TP1, and a
    generated startup is judged on the literal it froze (its own guard reads
    that line, an invalid one included).
    """
    pinned = PROFILE_PINNED_KEYS.get(plan.config.profile, {}).get("TP_SIZE", "")
    wanted = plan.env.get("TP_SIZE", "")
    if plan.origins.get("TP_SIZE") != "generated launch files":
        wanted = pinned or wanted or "1"
    try:
        return wanted, int(
            validate_value(
                specs_for(plan.config.mode)["TP_SIZE"], wanted, "launch settings"
            )
        )
    except (ConfigError, ValueError):
        return wanted, 0


def _topology_issues(plan: Plan, environ: dict[str, str]) -> None:
    """Refuse a topology these settings ask for but cannot house, with no GPU.

    Two rules the shipped recipes apply at launch, read here from the effective
    settings rather than from the hardware: ranks may not exceed the devices
    this launch names (configs/pennyroyal/tp-devices.sh, whose preprocessor
    sizing is copied below), and packed expert scales are single-rank only. So
    --check touches no device, and setup cannot call the file ready.
    """
    native = plan.config.mode == "native"
    key = "GPU" if native else "NVIDIA_GPU"
    wanted, tp = _tp_ranks(plan)
    if tp == 0:
        plan.issues.append(
            Issue(
                "error",
                f"Invalid TP_SIZE={wanted!r}. Enter a positive integer such as 1 or 2.",
                key="TP_SIZE",
                overridable=False,
            )
        )
        return
    required = tp
    sidecar = ""
    preprocess = plan.env.get("SGLANG_MM_PREPROCESS_DEVICE", "")
    index = preprocess.removeprefix("cuda:")
    if preprocess.startswith("cuda:") and _INT_RE.match(index) and int(index) >= tp:
        required = int(index) + 1
        sidecar = f" + the {preprocess} preprocessor"
    listed = plan.env.get("CUDA_VISIBLE_DEVICES" if native else key, "")
    if native and listed == "" and "CUDA_VISIBLE_DEVICES" in plan.env:
        # A blank saved CUDA_VISIBLE_DEVICES is the forwarded legacy key, not
        # zero devices: it asks the recipe for its own 0..TP_SIZE-1 list (the 27b
        # recipe's TP1 literal resolves to device 0). That list is exactly as
        # wide as the ranks, so only a dedicated preprocessor outgrows it.
        if required > tp:
            plan.issues.append(
                Issue(
                    "error",
                    f"A blank CUDA_VISIBLE_DEVICES leaves the devices to the "
                    f"recipe, which names the {tp} rank device(s) 0..{tp - 1}, and "
                    f"TP_SIZE={tp}{sidecar} needs {required}: name them (for "
                    f"example {'0,1' if required < 3 else '0,1,2'}) or move the "
                    f"preprocessor onto a model rank.",
                    key=key,
                    overridable=False,
                )
            )
    else:
        _device_count_issue(plan, key, listed, native, tp, required, sidecar)
    _packed_scales_issue(plan, environ, tp)


_FROZEN_GPU_RE = re.compile(r"^GPU=([^$\n]*)$", re.MULTILINE)
_FROZEN_STARTUP_RES = {
    "TP_SIZE": re.compile(r"^[ \t]*(?:export[ \t]+)?TP_SIZE=([^$\n]*)$", re.MULTILINE),
    "SGLANG_MM_PREPROCESS_DEVICE": re.compile(
        r"^[ \t]*export[ \t]+SGLANG_MM_PREPROCESS_DEVICE=([^$\n]*)$", re.MULTILINE
    ),
    # The width policy is a settings-block line like the rank count beside it, so
    # it is read the same way: the container sees only this file. A folder that
    # froze a policy keeps it however the settings file was edited afterwards; a
    # blank line asks the recipe (see the refusal below for a frozen typo).
    MTP_POLICY_KEY: re.compile(
        rf"^[ \t]*(?:export[ \t]+)?{MTP_POLICY_KEY}=([^$\n]*)$", re.MULTILINE
    ),
}
_FROZEN_SELECTOR_RE = re.compile(
    r"^[ \t]*-e PENNY_MOE_RUNNER_BACKEND=([^\s]*)$", re.MULTILINE
)


def _frozen_assignment(text: str, pattern: re.Pattern) -> Optional[str]:
    """One literal assignment this configurator emitted, or nothing at all.

    Only the exact shape `container_launch_files` writes is read -- one line,
    plain, single-quoted or double-quoted, never a shell expansion -- so the
    shipped example (`GPU="${NVIDIA_GPU:-0}"`), an edit that computes the value,
    an edit holding a list with a space in it, and a repeated line are all simply
    not a frozen setting. The pair of quotes around a hand-typed value is quoting
    for the shell, not a different value, so it comes off (and the pattern's
    ban on '$' is what keeps that literal from being an expansion waiting to
    happen: a backtick in it stays the literal character it is here, because no
    shell is parsed and no user code runs).
    """
    found = pattern.findall(text)
    if len(found) != 1:
        return None
    value = found[0].strip()
    if len(value) > 1 and value[0] == value[-1] and value[0] in "'\"":
        value = value[1:-1]
    if "$" in value or " " in value:
        return None
    return value


def _launch_file_text(path: Path) -> str:
    """The text of one generated launch file, or nothing when there is none."""
    try:
        return Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


def _adopt_generated_launch_settings(
    plan: Plan, startup_name: str, environ: dict[str, str]
) -> None:
    """Let an existing generated folder say what it will actually launch.

    The generated files carry the settings themselves and the container reads
    only them, so on a later --check they outrank the settings file they were
    generated from and the caller's shell. Otherwise a folder that froze
    TP_SIZE=2 could be judged at TP1 by a shell that exports nothing, and a
    folder that froze the recipe's default scales could be refused over a later
    export its launcher cannot pass. One knob stays inheritable: run.sh forwards
    the expert-scale selector from the caller when its own docker arguments do
    not state it, so for such a folder the current environment -- not a value
    somebody has since written into the settings file, which the launch never
    reads -- is what decides. Nothing here is saved over: a wizard creating a new
    set is validated on its own answers (see build_plan's adopt_generated flag),
    because the old folder is about to be left behind.
    """
    directory = plan.launch_dir
    if directory is None:
        return
    run_text = _launch_file_text(Path(directory) / "run.sh")
    if not run_text:
        return
    gpu = _frozen_assignment(run_text, _FROZEN_GPU_RE)
    if gpu is None:
        return  # no generated launch here, or not the narrow emitted form
    # A plain ./run.sh uses the profile chosen when this folder was generated.
    # An explicit CLI profile instead supplies its own --startup argument.
    if not plan.config.cli_profile:
        lines = run_text.splitlines()
        for profile, filename in STARTUP_BY_PROFILE.items():
            if (
                filename != startup_name
                and f'STARTUP="$SCRIPT_DIR/config/{filename}"' in lines
            ):
                plan.issues.append(
                    Issue(
                        "error",
                        f"run.sh selects {profile} ({filename}), but the settings select "
                        f"{plan.config.profile}. Use the matching settings or regenerate "
                        "the container folder for the new profile.",
                        key=PROFILE_KEY,
                        overridable=False,
                    )
                )
                return
    # run.sh forwards the selector only when its own arguments do not state it,
    # and then from the caller's environment: a value somebody has since written
    # into the settings file reaches this folder only when it is regenerated.
    frozen = {"NVIDIA_GPU": gpu}
    selector = _frozen_assignment(run_text, _FROZEN_SELECTOR_RE)
    selector_origin = "generated launch files"
    if selector is None:
        selector = environ.get(MOE_RUNNER_KEY, "").strip()
        selector_origin = "inherited by the generated launcher"
    frozen[MOE_RUNNER_KEY] = selector
    startup_text = _launch_file_text(Path(directory) / "config" / startup_name)
    for name, pattern in _FROZEN_STARTUP_RES.items():
        value = _frozen_assignment(startup_text, pattern)
        if value is not None:
            frozen[name] = value
    # The Live pair is a setting of the launcher rather than of the mounted
    # script, so it is read out of run.sh's own docker arguments, and both halves
    # are answered even when the folder carries neither: what this folder does is
    # what --check says, not what somebody has exported since it was generated.
    for name, value in _frozen_live_pair(run_text).items():
        frozen[name] = value
    for name, value in frozen.items():
        plan.env[name] = value
        plan.origins[name] = (
            selector_origin if name == MOE_RUNNER_KEY else ("generated launch files")
        )
    policy = frozen.get(MTP_POLICY_KEY, "")
    if (
        policy
        and plan.config.profile in MTP_POLICY_PROFILES
        and policy not in MTP_POLICY_SPEC
    ):
        # The image's shared selector stops the launch on a name it does not carry
        # and nothing else validates this file, so a frozen typo is refused here
        # rather than by the first ./run.sh. A blank means "the image answers" and
        # is not an error; a profile without the knob never reads the line.
        plan.issues.append(
            Issue(
                "error",
                f"{MTP_POLICY_KEY}={policy!r} in "
                f"{directory / 'config' / startup_name} is not one of "
                f"{', '.join(MTP_POLICY_CHOICES)}; name a policy or nothing in that "
                f"file, or regenerate the folder",
                key=MTP_POLICY_KEY,
                overridable=False,
            )
        )


def profile_unavailable(profile: str, name: str) -> bool:
    """True when the wizard should not offer a knob this profile does not have.

    Broader than the pinned values alone: the prepared NVMe snapshot folder is
    part of the PLE placement the 27b recipe does not have either, but a value
    left in an older file is unused rather than wrong, so it is not refused.
    """
    if name in PROFILE_PINNED_KEYS.get(profile, {}):
        return True
    return name in PROFILE_HIDDEN_KEYS.get(profile, ())


def _hicache_size_line(chosen: str, profile: str) -> str:
    """Say which --hicache-size the recipe will pass, and in which unit.

    The unit is decimal GB (server_args.hicache_size is an INT consumed as
    host_size * 1e9 bytes), never GiB, and it is separate from the PLE
    embedding table, which lives in its own host-RAM/NVMe placement.
    """
    default = PROFILE_HICACHE_SIZE_GB[profile]
    if chosen:
        return (
            f"RAM cache (HiCache): {chosen} GB as --hicache-size "
            f"(1 GB = 1e9 bytes, not GiB; the recipe default "
            f"{default} GB is not used)"
        )
    return (
        f"RAM cache (HiCache): {default} GB as --hicache-size "
        f"(1 GB = 1e9 bytes, not GiB; the recipe default for this "
        f"profile; unset keeps it)"
    )


def mtp_policy_default(profile: str, tp_ranks: int) -> str:
    """The policy this profile routes at this topology when nothing names one.

    Owned by the recipes (configs/pennyroyal/mtp-policy.sh): the single-GPU
    FR-Spec Next launch qualifies on fixed-w4, next-plain and every multi-rank
    launch on tiered, and an image or checkout predating that resolution answers
    the blank with tiered. This utility resolves no capacities and looks up no
    installed version, so the preview only hints at which of the two applies.
    """
    if profile == "next" and tp_ranks == 1:
        return MTP_POLICY_DEFAULT_TP1
    return MTP_POLICY_DEFAULT


def _mtp_policy_line(
    chosen: str, profile: str, origin: str = "", tp_ranks: int = 0
) -> str:
    """Say which width policy this launch routes, and what it launches at.

    Only the two native-MTP profiles have the setting: their recipe reads
    PENNY_MTP_POLICY, and one value names both the bundled policy file and the
    launch maximum that can carry it (a candidate wider than the launch width is
    refused, not resized, under captured graphs). The DFlash2 recipes route their
    own widths from their own policy file and never read the variable, so the
    line is empty for them and their summary is unchanged. A named policy gets the
    full statement: it is the operator's own decision and the flags are settled.
    """
    if profile not in MTP_POLICY_PROFILES:
        return ""
    if not chosen:
        # Nothing named: the launch's own files answer, and which answer a given
        # image or checkout holds is not this utility's to resolve, so no capacity
        # pair, policy file or launch flag is claimed here -- only which way the
        # hint points. The origin keeps the two no-choice shapes apart: a saved
        # blank suppresses the shell, absence lets it through.
        hint = (
            "3.3 single-GPU FR-Spec uses fixed-w4; older images use tiered"
            if mtp_policy_default(profile, tp_ranks) == MTP_POLICY_DEFAULT_TP1
            else "tiered"
        )
        how = "saved blank" if origin.startswith("saved file (blank") else "unset"
        return f"MTP width policy: recipe default ({how}: {hint})"
    if chosen not in MTP_POLICY_SPEC:
        return (
            f"MTP width policy: {chosen!r} is not one of "
            f"{', '.join(MTP_POLICY_CHOICES)}"
        )
    policy_file, steps, draft_tokens = MTP_POLICY_SPEC[chosen]
    return (
        f"MTP width policy: {chosen} — {MTP_POLICY_NOTE[chosen]}; "
        f"{RECIPE_DIR_RELPATH}/{policy_file} as --speculative-adaptive-config, "
        f"launched at --speculative-num-steps {steps} "
        f"--speculative-num-draft-tokens {draft_tokens} (from {origin})"
    )


MM_CACHE_KEYS = (MM_CACHE_DIR_KEY, MM_CACHE_SIZE_KEY)


def mm_cache_effective_pair(
    config: Config, environ: Mapping[str, str]
) -> dict[str, str]:
    """The pair one launch uses: the file's value, else what the shell exports.

    A key saved blank is an answer, not an absence, and it suppresses the exported
    value; a key the file does not mention is what the environment carries. This is
    the one resolution the check and the configurator share, so the pair that is
    validated, the pair that is saved and the pair a startup file is asked to state
    cannot drift apart into three different launches.
    """
    return {
        name: config.values[name] if name in config.values else environ.get(name, "")
        for name in MM_CACHE_KEYS
    }


def mm_cache_pair_problems(pair: Mapping[str, str]) -> list[tuple[str, str]]:
    """The rules one effective pair has to satisfy, as (key, message) refusals.

    A directory without a positive budget is the one combination the runtime refuses:
    the budget bounds the retained artifacts and the directory's own index records it,
    so a changed budget needs a fresh directory. A budget alone stays the per-worker
    cache each worker already has, 0 included. Padding fails rather than being trimmed
    away, because a recipe forwards what it receives verbatim and a padded value would
    otherwise launch a different path than the one the operator wrote.
    """
    problems: list[tuple[str, str]] = []
    for name, rule, reason in (
        (MM_CACHE_DIR_KEY, lambda value: value.startswith("/"), ABSOLUTE_DIR_RULE),
        (
            MM_CACHE_SIZE_KEY,
            lambda value: bool(WHOLE_MIB_RE.match(value)),
            MIB_BUDGET_RULE,
        ),
    ):
        value = pair.get(name, "")
        if not value:
            continue
        if len(value.splitlines()) > 1 or chr(0) in value:
            problems.append((name, f"{name} must not contain line breaks or NUL"))
        elif value != value.strip():
            problems.append(
                (name, f"{name} {SPACE_RULE}, got {quote_command_arg(value)}")
            )
        elif not rule(value):
            problems.append((name, f"{name} {reason}, got {quote_command_arg(value)}"))
    directory, budget = (pair.get(name, "") for name in MM_CACHE_KEYS)
    if directory.startswith("/") and (
        budget == "" or (WHOLE_MIB_RE.match(budget) and not budget.strip("0"))
    ):
        problems.append(
            (
                MM_CACHE_SIZE_KEY,
                f"{MM_CACHE_DIR_KEY}={quote_command_arg(directory)} needs a positive "
                f"{MM_CACHE_SIZE_KEY} budget in MiB, got {budget or 'nothing'}; a "
                "directory on its own is not a cache, and no cache at all is what "
                "every launch does today",
            )
        )
    return problems


def _startup_cache_assignment(text: str, name: str) -> tuple[bool, Optional[str]]:
    """What one startup file states about a cache key: present, and literal or not.

    Only the two literal assignment lines this project's own settings block carries
    are read. The file is never sourced or evaluated, so a computed value is reported
    as unverifiable rather than guessed at.
    """
    matches = re.findall(
        rf"^[ \t]*(?:export[ \t]+)?{re.escape(name)}=(.*)$", text, re.MULTILINE
    )
    if not matches:
        return False, None
    if len(matches) != 1:
        return True, None
    raw = matches[0]
    quote = None
    escaped = False
    for index, char in enumerate(raw):
        if escaped:
            escaped = False
        elif char == "\\" and quote != "'":
            escaped = True
        elif quote:
            if char == quote:
                quote = None
        elif char in "'\"":
            quote = char
        elif char == "#" and index > 0 and raw[index - 1] in " \t":
            raw = raw[:index].rstrip(" \t")
            break
    # Whitespace before an unquoted value starts a command in Bash; it is not
    # harmless padding around a saved-file value.
    if raw and raw[0].isspace() and raw.strip():
        return True, None
    raw = raw.rstrip(" \t")
    try:
        words = shlex.split(raw)
    except ValueError:
        return True, None
    if not raw:
        return True, ""
    if len(words) != 1:
        return True, None
    value = words[0]
    # Generated shell quoting can concatenate quoted fragments around an apostrophe.
    # Recognize its canonical form without evaluating shell expansions or commands.
    if raw == shlex.quote(value):
        return True, value
    # In an assignment, an adjacent hash is part of the value, not a comment.
    if raw == value and shlex.quote(raw.replace("#", "a")) == raw.replace("#", "a"):
        return True, value
    if raw.startswith("'") and raw.endswith("'") and raw.count("'") == 2:
        return True, value
    if (
        raw.startswith('"')
        and raw.endswith('"')
        and raw.count('"') == 2
        and not any(char in raw for char in "$`\\")
    ):
        return True, value
    return True, None


def _startup_file_cache_issue(
    startup: Path, pair: Mapping[str, str]
) -> Optional[Issue]:
    """Compare the mounted startup file's own two lines with the pair in use.

    That file decides this pair for a container launch, so a hand edit there, or a
    folder written before the settings existed, has to be named rather than reported
    as a cache the launch would use.
    """
    try:
        text = startup.read_bytes().decode("utf-8")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError):
        return Issue(
            "warn",
            f"Cannot read {startup}; its image cache settings are unverified",
            key=MM_CACHE_DIR_KEY,
        )
    stated: dict[str, str] = {}
    unknown: set[str] = set()
    for name in MM_CACHE_KEYS:
        present, value = _startup_cache_assignment(text, name)
        stated[name] = value if present and value is not None else ""
        if present and value is None:
            unknown.add(name)
    problems = [
        (key, message)
        for key, message in mm_cache_pair_problems(stated)
        if key not in unknown
    ]
    if problems:
        return Issue(
            "error",
            f"{startup}: " + "; ".join(message for _, message in problems),
            key=problems[0][0],
        )
    if unknown:
        return Issue(
            "warn",
            f"{startup} computes the image preprocessing cache settings, so this "
            "check cannot say what that launch shares; save the setup again to "
            "write plain values into the file",
            key=MM_CACHE_DIR_KEY,
        )
    if stated == {name: pair.get(name, "") for name in MM_CACHE_KEYS}:
        return None
    return Issue(
        "warn",
        f"{startup} states image preprocessing cache "
        f"{stated[MM_CACHE_DIR_KEY]!r} / {stated[MM_CACHE_SIZE_KEY]!r} where this "
        "configuration says "
        f"{pair.get(MM_CACHE_DIR_KEY, '')!r} / {pair.get(MM_CACHE_SIZE_KEY, '')!r}; "
        "the mounted file decides the container launch, so edit those two lines or "
        "save the setup again to write them from these settings"
        + (
            ""
            if any(stated.values())
            else " (a file with neither line predates these settings entirely)"
        ),
        key=MM_CACHE_DIR_KEY,
    )


def _mm_preprocess_cache_issues(plan: Plan, environ: dict[str, str]) -> None:
    """Check the image preprocessing cache pair this launch will really use.

    The pair is resolved once (see `mm_cache_effective_pair`), the shared rules are
    applied to that pair alone, and the startup file this container launch mounts is
    compared against it. An ambient value that a saved line overrides is never quoted
    back as this launch's problem, because nothing uses it.
    """
    pair = {name: plan.env.get(name, "") for name in MM_CACHE_KEYS}
    for key, message in mm_cache_pair_problems(pair):
        plan.issues.append(Issue("error", message, key=key))
    # `_adopt` trims an inherited value on the way into the plan, so padding on that
    # route is only visible on the environment entry it came from.
    for name in MM_CACHE_KEYS:
        if name in plan.config.values:
            continue
        exported = environ.get(name, "")
        if exported and exported != exported.strip():
            plan.issues.append(
                Issue(
                    "error",
                    f"{name} {SPACE_RULE}, got {quote_command_arg(exported)}",
                    key=name,
                )
            )
    directory = pair[MM_CACHE_DIR_KEY]
    if (
        directory.startswith("/")
        and plan.config.mode == "container"
        and not directory.startswith(("/cache/", "/dev/shm/"))
    ):
        plan.issues.append(
            Issue(
                "warn",
                f"{MM_CACHE_DIR_KEY}={quote_command_arg(directory)} is not under "
                "/cache or /dev/shm: those are the two writable places a container "
                "launch already provides (the mounted cache directory and "
                "--shm-size), and anywhere else lives in the container's own layer "
                "and disappears with it.",
                key=MM_CACHE_DIR_KEY,
            )
        )


def _mm_preprocess_cache_line(plan: Plan) -> str:
    """Say what this launch asks the preprocessing cache to do, in MiB.

    The three states are different decisions: a shared directory, the existing
    per-worker cache, and nothing. The unit is stated because the neighbouring
    HiCache setting counts decimal GB and the NIXL budget counts GiB.
    """
    directory = plan.env.get(MM_CACHE_DIR_KEY, "")
    budget = plan.env.get(MM_CACHE_SIZE_KEY, "")
    where = " inside the container" if plan.config.mode == "container" else ""
    if directory:
        return (
            f"image preprocessing cache: shared at {quote_command_arg(directory)}"
            f"{where} with a "
            f"{budget} MiB budget (1 MiB = 1024*1024 bytes, one budget for the "
            "whole directory; the directory keeps the budget its index "
            "recorded, so a different number needs a fresh directory)"
        )
    if budget:
        return (
            f"image preprocessing cache: {budget} MiB split across the "
            "tokenizer workers, no shared directory (0 = off)"
        )
    return "image preprocessing cache: off (no directory and no budget given)"


def _grafana_live_issues(plan: Plan) -> None:
    """Validate the effective pair, then say what it can and cannot do.

    Every value goes through the validator here, saved or inherited or frozen in
    an existing folder, because the settings file is not the only way one of these
    two names can arrive and a wrong one is likely to be the secret itself: so a
    refusal names the setting, never the value, and the unusable value is dropped
    from the environment before any output, save or forward can repeat it.

    Absent or blank on both is off, which is the ordinary launch. A destination
    with no token file is the one half-pair not to leave to the runtime: every
    push it configures comes back refused for a reason the operator has to go
    looking for, so this is not a thing 'save anyway' can settle. A token file
    with no destination is only dead weight -- with nothing to push to the
    publisher never starts, and an operator who cleared the destination to turn
    Live off keeps a launchable setup.
    """
    specs = specs_for(plan.config.mode)
    refused = False
    for name in GRAFANA_LIVE_KEYS:
        value = plan.env.get(name, "")
        if not value:
            continue
        try:
            plan.env[name] = validate_value(
                specs[name], value, plan.origins.get(name, "the settings")
            )
        except ConfigError as exc:
            plan.env[name] = ""
            refused = True
            # Not overridable: 'save anyway' here would approve a pair this
            # program has just refused to carry, secret and all, into the file
            # and the generated launch.
            plan.issues.append(
                Issue(
                    "error",
                    f"{exc} (the value is not repeated here)",
                    key=name,
                    overridable=False,
                )
            )
    url = plan.env.get(GRAFANA_LIVE_URL_KEY, "")
    token_file = plan.env.get(GRAFANA_LIVE_TOKEN_FILE_KEY, "")
    if refused:
        return  # one root cause, named once: the launch above is already refused.
    if url and not token_file:
        plan.issues.append(
            Issue(
                "error",
                f"{GRAFANA_LIVE_URL_KEY} needs {GRAFANA_LIVE_TOKEN_FILE_KEY}: the "
                "path of the file holding the Grafana-issued token (never the "
                "token itself, which belongs in no Pennyroyal file)",
                key=GRAFANA_LIVE_TOKEN_FILE_KEY,
                overridable=False,
            )
        )
    elif token_file and not url:
        plan.issues.append(
            Issue(
                "warn",
                f"{GRAFANA_LIVE_TOKEN_FILE_KEY} is set with no "
                f"{GRAFANA_LIVE_URL_KEY}, so Grafana Live stays off",
                key=GRAFANA_LIVE_URL_KEY,
            )
        )


def _grafana_live_line(plan: Plan) -> str:
    """What the optional pair is set up to do, with nothing but valid values shown.

    This is a statement about the settings this launch carries, not a claim that
    a frame arrived: the runtime publishes, and the folder forwards.
    """
    refused = any(
        issue.level == "error" and issue.key in GRAFANA_LIVE_KEYS
        for issue in plan.issues
    )
    if refused:
        return "Grafana Live: refused, nothing forwarded (see the error above)"
    url = plan.env.get(GRAFANA_LIVE_URL_KEY, "")
    token_file = plan.env.get(GRAFANA_LIVE_TOKEN_FILE_KEY, "")
    if not url:
        return "Grafana Live: off (no push destination forwarded)"
    where = " inside the container" if plan.config.mode == "container" else ""
    return (
        f"Grafana Live: configured to push to {quote_command_arg(url)}, with the "
        f"token read by the runtime from {quote_command_arg(token_file)}{where} "
        "(the token itself stays out of every Pennyroyal file)"
    )


def _frozen_live_pair(text: str) -> dict[str, str]:
    """The Live pair one generated run.sh forwards, blanks where it forwards nothing.

    Only the exact form `container_launch_files` writes is read -- one -e line,
    one shlex-quoted NAME=value, never a shell expansion -- and the value is
    shlex-split, not evaluated. A folder that names neither half does not push,
    whatever the settings file or today's shell says, so the absence has to be an
    answer and not a silence: a folder generated with Live off, and a pair
    exported afterwards, is an off launch.
    """
    found: dict[str, str] = {}
    for line in text.splitlines():
        if not line.startswith("  -e "):
            continue
        try:
            argument = shlex.split(line.strip())[1]
        except (ValueError, IndexError):
            continue
        name, sep, value = argument.partition("=")
        if sep and name in GRAFANA_LIVE_KEYS:
            found[name] = value
    return {name: found.get(name, "") for name in GRAFANA_LIVE_KEYS}


def _nixl_budget_line(budget: str) -> str:
    """Name the NIXL disk budget honestly: 0 means no cap, not cache off.

    Every numeric spelling of zero (0, 0.0, 0.00, .0, 00, 0.) is the same
    unlimited budget to the runtime, so the summary must not call any of them
    a cap. Anything that is not a number at all (a hand-edited value that
    failed validation elsewhere) never crashes the summary; it is shown as a
    cap and named by the plan's own error reporting.
    """
    try:
        unlimited = budget == "" or float(budget) == 0
    except ValueError:
        unlimited = False
    if unlimited:
        return (
            "NIXL disk budget: 0 GiB = no cap; the persistent NIXL cache "
            "stays enabled and keeps growing"
        )
    return (
        f"NIXL disk budget: {budget} GiB cap on the persistent NIXL "
        f"cache dirs (the cache stays enabled)"
    )


def _plan_container(
    config: Config,
    environ: dict[str, str],
    repo_root: Optional[Path],
    check_mounted_cache: bool = True,
    adopt_generated: bool = True,
) -> Plan:
    """Plan the ordinary prebuilt-container launch: run.sh plus mounted files.

    The settings resolve here; the launch files are generated from the shipped
    examples only when the operator saves in ./configure-penny, so a hand edit
    is never rewritten at launch time and the container itself needs no Python,
    no checkout, no Compose and no .env to start.
    """
    plan = Plan(config=config, env={}, argv=[])
    root = Path(_expand(str(repo_root or discover_repo_root()), Path.cwd()))
    plan.repo_root = root
    templates = root / LAUNCH_RELPATH
    saved_file = (
        Path(config.path) if config.path else default_config_path("container", root)
    )

    launch_dir = Path(
        _expand(
            _adopt(plan, config, environ, "LAUNCH_DIR")
            or _expand(DEFAULT_CONTAINER_LAUNCH_DIR, root),
            root,
        )
    )
    plan.launch_dir = launch_dir

    for name in (
        "HOST_MODELS_ROOT",
        "HOST_CACHE_BASE",
        "HOST_NIXL_STORAGE_BASE",
        "NIXL",
        "PENNY_PLE_BACKEND",
        "PENNY_PLE_NVME_MODEL",
        "SGLANG_SM120_ONLINE_MXFP8",
        "SGLANG_MM_PREPROCESS_DEVICE",
        "SGLANG_FORWARD_UNKNOWN_TOOLS",
        MM_CACHE_DIR_KEY,
        MM_CACHE_SIZE_KEY,
        "MAX_RUNNING_REQUESTS",
        "MAX_MAMBA_CACHE_SIZE",
        "MAX_TOTAL_TOKENS",
        "SGLANG_HICACHE_NIXL_MAX_CACHE_GB",
        "PENNY_HICACHE_SIZE_GB",
        "SGLANG_HICACHE_TORCH_PINNED_ALLOC",
        "USER_ID",
        "GROUP_ID",
        "TP_SIZE",
        MTP_POLICY_KEY,
    ):
        _adopt(plan, config, environ, name)
    # Settings the generated launch forwards but no KeySpec owns: the saved
    # file wins over the caller's shell, exactly like every other setting, and
    # an inherited value still reaches the running container, as Compose's
    # ${VAR:-} forwarding would.
    for name in CONTAINER_PASSTHROUGH_KEYS:
        if name in config.unknown:
            plan.env[name] = config.unknown[name]
            plan.origins[name] = "saved file"
        else:
            _adopt(plan, config, environ, name)
    # The saved names are the variables the generated run.sh writes, so no
    # translation happens here and the file stays the single source of truth.
    gpu = _adopt(plan, config, environ, "NVIDIA_GPU") or "0"
    port = _adopt(plan, config, environ, "PENNYROYAL_PORT") or "8001"
    image = _adopt(plan, config, environ, "PENNYROYAL_IMAGE") or DEFAULT_IMAGE
    for name, value in config.unknown.items():
        plan.env[name] = value
        if name not in CONTAINER_PASSTHROUGH_KEYS:
            # Nothing reads it: the mounted script names its own settings and
            # run.sh forwards the documented runtime knobs (the list the manual
            # Compose file forwards). Saying so beats a launch that quietly
            # ignores a key the operator put in the file.
            plan.issues.append(
                Issue(
                    "warn",
                    f"{name}={value} is saved but no Pennyroyal container "
                    "launch file reads it; the startup script owns its "
                    "settings and run.sh forwards "
                    f"{', '.join(CONTAINER_PASSTHROUGH_KEYS)}",
                    key=name,
                )
            )
    plan.env[PROFILE_KEY] = config.profile

    # An unset target follows the selected profile instead of always Next;
    # an explicit path from the file or the environment always wins.
    target = resolve(config, environ, "TARGET_MODEL")
    if target.value:
        plan.env["TARGET_MODEL"] = target.value
    else:
        plan.env["TARGET_MODEL"] = CONTAINER_DEFAULT_TARGET[config.profile]
    plan.origins["TARGET_MODEL"] = target.origin or "profile default"
    draft = resolve(config, environ, "DRAFT_MODEL")
    if draft.value:
        plan.env["DRAFT_MODEL"] = draft.value
    elif config.profile in DRAFT_PROFILES:
        plan.env["DRAFT_MODEL"] = CONTAINER_DEFAULT_DRAFT[config.profile]
    plan.origins["DRAFT_MODEL"] = draft.origin or (
        "profile default" if config.profile in DRAFT_PROFILES else "not used"
    )

    disk_tier = plan.env.get("NIXL", "on")
    startup_name = STARTUP_BY_PROFILE[config.profile]
    toml_name = NIXL_TOML_BY_PROFILE[config.profile]
    # The shipped examples are the template for the generated launch; a missing
    # one is a broken checkout, and nothing here guesses a replacement. The NIXL
    # TOML is only part of the picture while the disk tier is mounted: requiring
    # it when the tier is off would ask for a file nothing reads.
    relative = [Path("run.sh"), Path("config") / startup_name]
    if disk_tier == "on":
        relative.append(Path("config") / toml_name)
    for missing in relative:
        if not (templates / missing).is_file():
            plan.issues.append(
                Issue("error", f"launch template is missing: " f"{templates / missing}")
            )
    if not Path(saved_file).is_file():
        plan.issues.append(
            Issue(
                "warn",
                f"container settings do not exist yet: "
                f"{saved_file}; create them with "
                f"./configure-penny --container",
            )
        )
    if not (launch_dir / "run.sh").is_file():
        plan.issues.append(
            Issue(
                "warn",
                f"no generated launch yet: save the "
                f"settings with ./configure-penny "
                f"--container to write "
                f"{launch_dir / 'run.sh'}",
            )
        )
    # When the folder already exists, its generated files are the launch: the
    # topology they emitted outranks these settings and this shell, because the
    # container reads only those files and run.sh options would repeat them. A
    # save of a new set is the exception -- those answers are what will be
    # written, and the folder being left behind has no vote.
    if adopt_generated:
        _adopt_generated_launch_settings(plan, startup_name, environ)
    gpu = plan.env.get("NVIDIA_GPU") or gpu
    # The models root is bind-mounted read-only, so it only has to exist and be
    # readable here; the cache roots must be writable by the configured runtime
    # identity. We report that assumption; we never chown or sudo. With the
    # disk tier off there is no /nixl mount at all, so its host root is neither
    # required nor checked (and nothing in it is deleted).
    for name, writable in (
        ("HOST_MODELS_ROOT", False),
        ("HOST_CACHE_BASE", True),
        ("HOST_NIXL_STORAGE_BASE", True),
    ):
        if name == "HOST_NIXL_STORAGE_BASE" and disk_tier == "off":
            continue
        value = plan.env.get(name, "")
        if not value:
            plan.issues.append(Issue("error", f"{name} is not set", key=name))
            continue
        if not Path(value).is_absolute():
            plan.issues.append(
                Issue(
                    "error",
                    f"{name} must be an absolute host " f"path: {value}",
                    key=name,
                )
            )
            continue
        _check_root(
            plan,
            name,
            value,
            writable=writable,
            runtime_identity=_runtime_identity(plan) if writable else "",
        )
    # run.sh options win over its own settings, so the printed command carries
    # the validated values and cannot run on a stale or ambient one.
    plan.argv = [
        str(launch_dir / "run.sh"),
        "--startup",
        str(launch_dir / "config" / startup_name),
        "--image",
        image,
        "--models",
        plan.env.get("HOST_MODELS_ROOT", ""),
        "--cache",
        plan.env.get("HOST_CACHE_BASE", ""),
        "--port",
        port,
        "--gpu",
        gpu,
        "--user",
        f"{plan.env.get('USER_ID', '1000')}" f":{plan.env.get('GROUP_ID', '1000')}",
    ]
    if disk_tier == "on":
        plan.argv += [
            "--nixl-root",
            plan.env.get("HOST_NIXL_STORAGE_BASE", ""),
            "--nixl-config",
            str(launch_dir / "config" / toml_name),
        ]
    else:
        plan.argv.append("--no-nixl")
    if plan.env.get("PENNY_PLE_BACKEND") == "nvme":
        plan.argv.append("--nvme-ple")
    plan.forced_env = dict(plan.env)
    models_root = plan.env.get("HOST_MODELS_ROOT", "")
    if models_root:
        for name in ("TARGET_MODEL", "DRAFT_MODEL"):
            path_value = plan.env.get(name, "")
            if not path_value:
                continue
            issue = container_mount_issue(models_root, path_value, name)
            if issue:
                plan.issues.append(issue)
        # The prepared NVMe PLE snapshot is read inside the container like any
        # other model path, so it gets the same mount check: an arbitrary host
        # directory would be forwarded and then simply not exist there. The
        # choice stays independent of the disk tier above.
        if plan.env.get("PENNY_PLE_BACKEND") == "nvme":
            snapshot = plan.env.get("PENNY_PLE_NVME_MODEL", "")
            if not snapshot:
                plan.issues.append(
                    Issue(
                        "error",
                        "PENNY_PLE_BACKEND=nvme needs PENNY_PLE_NVME_MODEL "
                        "(the prepared snapshot under the /models mount)",
                        key="PENNY_PLE_NVME_MODEL",
                    )
                )
            else:
                issue = container_mount_issue(
                    models_root, snapshot, "PENNY_PLE_NVME_MODEL"
                )
                if issue:
                    plan.issues.append(issue)
    _profile_pinned_issues(plan)
    _topology_issues(plan, environ)
    _mm_preprocess_cache_issues(plan, environ)
    _grafana_live_issues(plan)

    if check_mounted_cache:
        issue = _startup_file_cache_issue(
            launch_dir / "config" / startup_name,
            {name: plan.env.get(name, "") for name in MM_CACHE_KEYS},
        )
        if issue is not None:
            plan.issues.append(issue)

    plan.next_command = " ".join(quote_command_arg(arg) for arg in plan.argv)
    plan.summary = [
        "mode: container",
        _profile_line(config),
        f"config: {config.source}",
        f"launch directory: {launch_dir}",
        f"generated startup script: config/{startup_name}",
        f"image: {image}",
        f"recipe in the image: configs/pennyroyal/{recipe_for(config.profile)}",
        f"host models root: {models_root or 'not set'} -> {CONTAINER_MODELS_TARGET}",
        f"target: {plan.env['TARGET_MODEL']} ({plan.origins['TARGET_MODEL']})",
        f"draft: {plan.env.get('DRAFT_MODEL', 'not used by this profile')}",
        f"writable caches: {plan.env.get('HOST_CACHE_BASE', 'not set')}",
        _disk_tier_line(disk_tier, plan.env.get("HOST_NIXL_STORAGE_BASE", "off")),
        f"runtime identity: {plan.env.get('USER_ID', '1000')}"
        f":{plan.env.get('GROUP_ID', '1000')}",
        f"API port: {port}",
        f"GPU: {gpu}",
        _hicache_size_line(plan.env.get("PENNY_HICACHE_SIZE_GB", ""), config.profile),
        _mm_preprocess_cache_line(plan),
        _grafana_live_line(plan),
    ]
    policy_line = _mtp_policy_line(
        plan.env.get(MTP_POLICY_KEY, ""),
        config.profile,
        plan.origins.get(MTP_POLICY_KEY, ""),
        _tp_ranks(plan)[1],
    )
    if policy_line:
        plan.summary.append(policy_line)
    if disk_tier == "on":
        plan.summary.append(
            _nixl_budget_line(plan.env.get("SGLANG_HICACHE_NIXL_MAX_CACHE_GB", "0"))
        )
    return plan


CONTAINER_DEFAULT_TARGET = {
    "next": f"{CONTAINER_MODELS_TARGET}/RadixArk-Qwen3.8-Flash-Next-NVFP4",
    "next-plain": f"{CONTAINER_MODELS_TARGET}/RadixArk-Qwen3.8-Flash-Next-NVFP4",
    "next-dflash2": f"{CONTAINER_MODELS_TARGET}/RadixArk-Qwen3.8-Flash-Next-NVFP4",
    "27b": f"{CONTAINER_MODELS_TARGET}/Qwen3.8-27B-FP8",
}
CONTAINER_DEFAULT_DRAFT = {
    "next-dflash2": f"{CONTAINER_MODELS_TARGET}/incoai-Qwen3.8-Flash-Next-DFlash2",
    "27b": f"{CONTAINER_MODELS_TARGET}/Qwen3.8-27B-DFlash2",
}


def _read_template(path: Path, purpose: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read the {purpose} template {path}: {exc}") from exc


def _set_setting(text: str, template: str, lhs: str, value: str) -> str:
    """Rewrite one `LHS=...` line of a shipped launch file.

    Generation edits the same settings block the operator would edit by hand, so
    what lands on disk stays an ordinary runnable file. A setting the template
    does not carry is skipped rather than invented: that is the profile's own
    pinned value (the 27b recipe, for example, hard-codes its capacity and TP1),
    and the shipped file remains the truth for it.
    """
    pattern = re.compile(rf"^({re.escape(lhs)}=)[^\n]*$", re.MULTILINE)
    return pattern.sub(lambda match: f"{match.group(1)}{value}", text, count=1)


def _has_setting(text: str, lhs: str) -> bool:
    return re.search(rf"^{re.escape(lhs)}=", text, re.MULTILINE) is not None


def _forward_runtime_env(text: str, plan: Plan) -> str:
    """Name in run.sh the runtime settings the mounted script does not decide.

    These are knobs the startup script either never mentions, or mentions only
    as a default it honours (SGLANG_FORWARD_UNKNOWN_TOOLS): the docker arguments
    have to carry the operator's choice, because nothing reads the saved file
    when the container starts. The width policy is deliberately absent here: the
    startup script names it in its own settings block, exactly like the capacity
    knobs and the PLE backend, so the generated file is the one place that value
    lives."""
    anchor = "docker_args=(\n  run --rm --init\n"
    if anchor not in text:
        raise ConfigError(
            "the run.sh template has no docker argument list to " "extend"
        )
    keys = [
        key
        for key in CONTAINER_PASSTHROUGH_KEYS
        if (
            # A saved blank for one of these overrides is the explicit default
            # choice: it travels as `-e NAME=` (which the image entrypoint reads as
            # unset) so run.sh cannot let the caller's shell answer for it. Every
            # other passthrough key keeps forwarding only a nonempty value.
            (key in EXPERIMENTAL_EXEC_KEYS and key in plan.env)
            or bool(plan.env.get(key))
        )
        and not (key in DISK_ONLY_KEYS and plan.env.get("NIXL", "on") == "off")
    ]
    lines = [f"  -e {shlex.quote(f'{key}={plan.env[key]}')}" for key in keys]
    if not lines:
        return text
    block = (
        "\n".join(
            [
                "  # Pennyroyal setup: runtime settings the mounted startup script "
                "leaves",
                "  # to the container environment, written here so the launch needs no "
                "config",
                "  # file, no host Python and no configurator at container start.",
            ]
            + lines
        )
        + "\n"
    )
    return text.replace(anchor, anchor + block, 1)


def _render_startup(template: Path, plan: Plan, disk_tier: str) -> str:
    text = _read_template(template, "startup script")
    pinned = PROFILE_PINNED_KEYS.get(plan.config.profile, {})
    choices = {
        "TARGET_MODEL": plan.env.get("TARGET_MODEL", ""),
        "DRAFT_MODEL": plan.env.get("DRAFT_MODEL", ""),
        "HICACHE_SIZE_GB": plan.env.get("PENNY_HICACHE_SIZE_GB", ""),
        "TP_SIZE": plan.env.get("TP_SIZE", ""),
        "PENNY_PLE_BACKEND": plan.env.get("PENNY_PLE_BACKEND", ""),
        "export SGLANG_MM_PREPROCESS_DEVICE": plan.env.get(
            "SGLANG_MM_PREPROCESS_DEVICE", ""
        ),
        # The optional image preprocessing cache pair, stated the same way the
        # capacity knobs are: this file is what a container launch reads, and a
        # blank (the default) leaves the shipped blank line, which is off.
        MM_CACHE_DIR_KEY: plan.env.get(MM_CACHE_DIR_KEY, ""),
        MM_CACHE_SIZE_KEY: plan.env.get(MM_CACHE_SIZE_KEY, ""),
        "MAX_RUNNING_REQUESTS": plan.env.get("MAX_RUNNING_REQUESTS", ""),
        "MAX_MAMBA_CACHE_SIZE": plan.env.get("MAX_MAMBA_CACHE_SIZE", ""),
        # The disk tier always has to be stated: run.sh decides the mount
        # separately and the two choices must agree.
        "NIXL": disk_tier,
        # The width policy is stated the same way, in the same block: this file
        # is what the container launch reads, so a resolved choice belongs in
        # it and a setup that named no policy writes nothing (the shipped line
        # stays, which is how an older template keeps the answer it shipped with).
        # A startup script without the setting (the DFlash2 pair) is skipped
        # by the same check that skips a pinned knob.
        MTP_POLICY_KEY: plan.env.get(MTP_POLICY_KEY, ""),
    }
    for lhs, value in choices.items():
        if lhs in MM_CACHE_KEYS:
            # Clearing a value must replace template edits too. Missing or repeated
            # anchors cannot produce a launcher that represents the saved pair.
            assignments = re.findall(
                rf"^[ \t]*(?:export[ \t]+)?{re.escape(lhs)}=", text, re.MULTILINE
            )
            if len(assignments) != 1 or not _has_setting(text, lhs):
                raise ConfigError(f"{template}: expected one {lhs}= settings line")
            if _startup_cache_assignment(text, lhs)[1] is None:
                raise ConfigError(f"{template}: {lhs} must be a single-line literal")
            text = _set_setting(
                text, template.name, lhs, quote_command_arg(value) if value else ""
            )
            continue
        # A knob this profile's recipe pins is not the configurator's to write:
        # the shipped file stays the truth for it, so a generated script can
        # never claim a setting the launch line ignores (see the plan check in
        # _profile_pinned_issues, which refuses such a saved choice anyway).
        if lhs.removeprefix("export ") in pinned:
            continue
        if value and _has_setting(text, lhs):
            text = _set_setting(text, template.name, lhs, quote_command_arg(value))
    return text


def container_launch_files(plan: Plan) -> list[tuple[Path, str]]:
    """The ordinary files a saved container setup generates.

    Copies of the shipped docker/pennyroyal/launch examples carrying the
    validated settings: run.sh (image, GPU, port, mounts, disk tier) plus the
    profile's startup script, and its NIXL TOML only when the disk tier is on.
    """
    root = plan.repo_root or discover_repo_root()
    templates = Path(root) / LAUNCH_RELPATH
    launch_dir = plan.launch_dir or Path(
        _expand(plan.env.get("LAUNCH_DIR", "") or DEFAULT_CONTAINER_LAUNCH_DIR, root)
    )
    profile = plan.config.profile
    startup_name = STARTUP_BY_PROFILE[profile]
    toml_name = NIXL_TOML_BY_PROFILE[profile]
    disk_tier = plan.env.get("NIXL", "on")
    run_text = _read_template(templates / "run.sh", "run.sh")
    for lhs, value in (
        ("IMAGE", quote_command_arg(plan.env.get("PENNYROYAL_IMAGE", DEFAULT_IMAGE))),
        # $SCRIPT_DIR has to survive to the shell, so this one stays in
        # double quotes instead of the literal quoting the paths get.
        ("STARTUP", f'"$SCRIPT_DIR/config/{startup_name}"'),
        ("HOST_MODELS_ROOT", quote_command_arg(plan.env.get("HOST_MODELS_ROOT", ""))),
        ("HOST_CACHE_BASE", quote_command_arg(plan.env.get("HOST_CACHE_BASE", ""))),
        (
            "HOST_NIXL_STORAGE_BASE",
            quote_command_arg(plan.env.get("HOST_NIXL_STORAGE_BASE", "")),
        ),
        ("PORT", plan.env.get("PENNYROYAL_PORT", "8001")),
        ("GPU", plan.env.get("NVIDIA_GPU", "0")),
        (
            "RUN_AS",
            f"{plan.env.get('USER_ID', '1000')}" f":{plan.env.get('GROUP_ID', '1000')}",
        ),
        ("NIXL", disk_tier),
        ("NVME_PLE", "on" if plan.env.get("PENNY_PLE_BACKEND") == "nvme" else "off"),
    ):
        run_text = _set_setting(run_text, "run.sh", lhs, value)
    run_text = _forward_runtime_env(run_text, plan)
    files = [
        (launch_dir / "run.sh", run_text),
        (
            launch_dir / "config" / startup_name,
            _render_startup(templates / "config" / startup_name, plan, disk_tier),
        ),
    ]
    if disk_tier == "on":
        files.append(
            (
                launch_dir / "config" / toml_name,
                _read_template(templates / "config" / toml_name, "NIXL config"),
            )
        )
    return files


def write_container_files(plan: Plan) -> list[Path]:
    """Create the generated launch files (run.sh, startup script, NIXL TOML).

    Generation is a save-time act, never a launch-time one, and a save only
    ever writes fresh paths: an existing file is never replaced, so ./run.sh
    afterwards runs exactly the files the operator has in that folder.
    """
    return create_new_files(container_launch_files(plan))


def container_mount_issue(
    host_models_root: str, container_path: str, name: str
) -> Optional[Issue]:
    """Constrain container paths to the read-only /models mount."""
    if not container_path.startswith(f"{CONTAINER_MODELS_TARGET}/"):
        return Issue(
            "error",
            f"{name} must live under {CONTAINER_MODELS_TARGET}/ "
            f"because only the host models root is mounted "
            f"there: {container_path}",
        )
    relative = container_path[len(CONTAINER_MODELS_TARGET) :].lstrip("/")
    host_path = Path(host_models_root) / relative
    if not host_path.exists():
        return Issue(
            "error",
            f"{name} does not exist under the models mount: "
            f"{container_path} (expected host path {host_path})",
        )
    return None


# --------------------------------------------------------------------------
# Optional GPU discovery: nvidia-smi when present, manual entry otherwise
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Gpu:
    index: str
    name: str

    def label(self) -> str:
        return f"{self.index} — {self.name}"


def discover_gpus(
    runner: Optional[object] = None, timeout: float = 10.0
) -> tuple[list[Gpu], str]:
    """Best-effort readable GPU list. Never imports CUDA; never fails hard.

    Multi-GPU Compose topology overrides stay an advanced manual task; the
    caller explains that instead of guessing a new generator.
    """
    if runner is None:
        tool = shutil.which("nvidia-smi")
        if not tool:
            return [], (
                "nvidia-smi was not found; enter a GPU index or UUID " "manually."
            )
        runner_cmd: list[str] = [
            tool,
            "--query-gpu=index,name",
            "--format=csv,noheader",
        ]
        try:
            completed = subprocess.run(
                runner_cmd, capture_output=True, text=True, timeout=timeout, check=False
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return [], (
                f"nvidia-smi could not run ({exc}); enter a GPU index " "manually."
            )
        if completed.returncode != 0:
            return [], (
                "nvidia-smi reported no usable GPUs; enter a GPU index " "manually."
            )
        text = completed.stdout
    else:  # pragma: no cover - test seam
        try:
            text = runner()  # type: ignore[operator]
        except Exception as exc:  # noqa: BLE001 - display the reason only
            return [], f"GPU query failed ({exc}); enter a GPU index manually."
    gpus: list[Gpu] = []
    for line in text.splitlines():
        fields = [item.strip() for item in line.split(",")]
        if len(fields) >= 2 and _INT_RE.match(fields[0]):
            gpus.append(Gpu(index=fields[0], name=", ".join(fields[1:])))
    if not gpus:
        return [], ("no GPUs were reported; enter a GPU index or UUID manually.")
    return gpus, ""


# --------------------------------------------------------------------------
# Presentation
# --------------------------------------------------------------------------


def format_plan(plan: Plan, show_env: bool = False) -> str:
    lines = ["Pennyroyal configuration"]
    lines.extend(f"  {line}" for line in plan.summary)
    lines.append(f"  launch command: {launch_display(plan)}")
    # The command the operator should run next, with the exact config path and
    # profile that produced this plan, valid from any working directory.
    lines.append(f"  next command: {plan.next_command}")
    for issue in plan.errors:
        lines.append(f"  ERROR: {issue.message}")
    for issue in plan.warnings:
        lines.append(f"  note:  {issue.message}")
    if show_env:
        lines.append("  environment for the launch:")
        for key in sorted(plan.env):
            lines.append(f"    {key}={quote_value(plan.env[key])}")
    return "\n".join(lines)


def launch_display(plan: Plan) -> str:
    """What actually runs, including the values that make it reproducible.

    The recipe itself (or the generated run.sh) is named together with every
    environment value the validated plan supplies, so nothing runs on a secret
    ambient value that was not shown here first.
    """
    body = " ".join(quote_command_arg(arg) for arg in plan.argv)
    # Show every value the plan supplies, including the effective runtime
    # selection (REPO_ROOT, SGLANG_EXE, PYTHON), so no displayed launch hides
    # an inherited variable behind a default.
    prefix = " ".join(
        f"{key}={quote_command_arg(value)}" for key, value in sorted(plan.env.items())
    )
    return f"{prefix} {body}" if prefix else body


def plan_document(plan: Plan) -> dict[str, object]:
    return {
        "mode": plan.config.mode,
        "profile": plan.config.profile,
        "source": plan.config.source,
        "path": str(plan.config.path) if plan.config.path else None,
        "saved": {**plan.config.values, PROFILE_KEY: plan.config.profile},
        "unknown": plan.config.unknown,
        "origins": plan.origins,
        "environment": plan.env,
        "argv": plan.argv,
        "next_command": plan.next_command,
        "summary": plan.summary,
        "issues": [
            {"level": issue.level, "message": issue.message} for issue in plan.issues
        ],
    }


# --------------------------------------------------------------------------
# Command line: the non-interactive face behind --check / --show-config
# --------------------------------------------------------------------------

HELP_EPILOG = """\
Files and precedence:
  native config    ~/.config/pennyroyal/pennyroyal.env (0600, user-owned)
  container config ~/.config/pennyroyal/pennyroyal-container.env, the
                   configurator's own file: each save ./configure-penny
                   --container writes a NEW timestamped copy of these
                   settings plus a fresh timestamped folder holding an
                   ordinary run.sh, a startup script (and a NIXL TOML when
                   the disk tier is on); previous files are never replaced,
                   and the container then reads only those files --
                   no host Python, checkout, Compose or .env at container start.
  --config PATH wins over PENNYROYAL_CONFIG, which wins over the default above.
  A key saved in the file wins over an inherited environment variable. A key
  saved explicitly blank suppresses the inherited value: it resets to the
  documented default for keys that have one, and exports an empty value for
  recipe-owned keys so the recipe's own default fires. A key that is not
  saved keeps the value it inherited, or the recipe's own default. So
  PENNY_MTP_POLICY (the native-MTP width policy: tiered, adaptive or fixed-w4)
  can be chosen from the shell while unsaved, and saved by the wizard afterwards;
  a saved value then wins like any other, and a policy change applies on the next
  process start. The file is never shell-sourced or eval'd; unknown keys are
  preserved and exported as-is.
  Validation here never imports the model stack or CUDA.
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="penny_config.py",
        description="Validate and display the saved Pennyroyal configuration.",
        epilog=HELP_EPILOG,
    )
    parser.add_argument(
        "--mode", choices=MODES, default="native", help="native (default) or container"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="explicit saved-config path (wins over discovery)",
    )
    parser.add_argument(
        "--profile",
        choices=PROFILES,
        default=None,
        help="override the saved profile for this run",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate only; exit 1 on any error, no GPU needed",
    )
    parser.add_argument(
        "--show-config",
        action="store_true",
        help="resolved configuration and launch command",
    )
    parser.add_argument(
        "--show-env",
        action="store_true",
        help="also list the environment the launch would use",
    )
    parser.add_argument(
        "--print-env",
        action="store_true",
        help="print the resolved config as .env body text",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="machine-readable output between JSON markers",
    )
    parser.add_argument(
        "--launch", action="store_true", help=argparse.SUPPRESS
    )  # exec the validated plan here
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    environ = dict(os.environ)
    try:
        repo_root = discover_repo_root()
        path, _origin = discover_config_path(args.mode, environ, repo_root, args.config)
        config = load_config(args.mode, path, environ, repo_root)
        if args.profile:
            # An explicit CLI profile beats the saved file for this run only;
            # it is not written back anywhere.
            config.cli_profile = args.profile
            config.profile = validate_profile(args.profile, args.mode)
            config.profile_origin = "--profile"
        plan = build_plan(args.mode, config, environ)
    except ConfigError as exc:
        print(f"Pennyroyal config error: {exc}", file=sys.stderr)
        return 2
    if args.launch:
        # One validated plan, one real execution: this process becomes the
        # recipe (or docker compose) with exactly the resolved environment, so
        # the shell never parses a plan and nothing is eval'd anywhere. The
        # summary stays on stderr so it remains readable before the exec.
        print(format_plan(plan), file=sys.stderr, flush=True)
        if plan.errors:
            for issue in plan.errors:
                print(f"check failed: {issue.message}", file=sys.stderr)
            return 1
        os.execvpe(plan.argv[0], plan.argv, {**environ, **plan.env})
        return 1  # unreachable
    if args.json:
        print(JSON_BEGIN)
        print(json.dumps(plan_document(plan), indent=2, sort_keys=True))
        print(JSON_END)
    elif args.print_env:
        sys.stdout.write(
            serialize_env(
                [("saved", sorted(plan.config.values.items()))],
                header=(f"{PROFILE_KEY}={quote_value(plan.config.profile)}",),
            )
        )
    else:
        print(format_plan(plan, show_env=args.show_env))
    for issue in plan.errors:
        print(f"check failed: {issue.message}", file=sys.stderr)
    return 1 if plan.errors else 0


def discover_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


if __name__ == "__main__":
    raise SystemExit(main())
