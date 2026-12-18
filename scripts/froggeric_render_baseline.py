#!/usr/bin/env python3
"""Render the Penny froggeric template through the Python chat-template path
(HF transformers' Jinja renderer, the same engine behind
``tokenizer.apply_chat_template``) and print the exact prompt text for the
cases the Rust chat route's focused tests assert.

Run from the repo root (or pass a repo root). The Rust counterparts in
``rust/sglang-server/src/api_server/openai/chat.rs`` (module tests,
``froggeric_*`` / ``named_tool_choice_*`` / ``numeric_effort_*`` cases) must
produce byte-identical prompts.

Two stages mirror the real serving path, using the actual sglang classes when
importable (an installed sglang, e.g. on the build host):

* ``Tool.model_dump()`` (``serving_chat._process_messages`` lines 1185-1193)
  produces the tool declarations handed to the template — declared-field
  order, Python defaults (``strict`` false, nullable ``description`` /
  ``parameters``, ``defer_loading`` null at tool level and popped at function
  level unless set). When sglang is not importable this file falls back to a
  verbatim replica of that dump (review-verified against the real model).
* ``serving_chat.normalize_assistant_tool_call_arguments`` (strict) parses
  every assistant tool-call ``arguments`` JSON string into an object before
  rendering; the replica applies the identical rule.

``resolve_chat_template_kwargs`` on the Rust side merges
``--default-chat-template-kwargs`` (the profile pins
``{"enable_thinking":true,"preserve_thinking":true,"reasoning_effort":"medium"}``,
see ``configs/pennyroyal/reasoning-effort.sh``; ``PENNY_REASONING_EFFORT=xhigh``
rewrites the pinned tier — case ``plain_defaults_xhigh``; a fine-grained
numeric effort — case ``plain_numeric_effort``) with the per-request
overrides of each case.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from transformers.utils.chat_template_utils import render_jinja_template

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
TEMPLATE_SRC = (ROOT / "configs/pennyroyal/templates/froggeric-v22.5.jinja").read_text()
# Same normalization Rust applies when loading a bare .jinja template file.
TEMPLATE = TEMPLATE_SRC.strip("\n").replace("\\n", "\n")

try:  # the real pydantic model when an sglang install is importable
    from sglang.srt.entrypoints.openai.protocol import Tool

    def tool_dump(raw: dict) -> dict:
        return Tool.model_validate(raw).model_dump()

except Exception:  # replica of `Tool.model_dump()` (see module docstring)

    def tool_dump(raw: dict) -> dict:
        fn = raw.get("function") or {}
        function = {
            "description": fn.get("description"),
            "name": fn.get("name"),
            "parameters": fn.get("parameters"),
            "strict": bool(fn.get("strict", False)),
        }
        defer = raw.get("defer_loading")
        fn_defer = fn.get("defer_loading")
        if fn_defer is None:
            fn_defer = defer  # _propagate_defer_loading
        if fn_defer is not None:
            function["defer_loading"] = fn_defer
        return {
            "type": raw.get("type", "function"),
            "function": function,
            "defer_loading": defer,
        }


try:
    from sglang.srt.entrypoints.openai.serving_chat import (
        normalize_assistant_tool_call_arguments as _normalize_message,
    )

    def normalize(messages: list[dict]) -> list[dict]:
        for message in messages:
            _normalize_message(message, strict=True)
        return messages

except Exception:  # replica of the strict normalizer (see module docstring)

    def normalize(messages: list[dict]) -> list[dict]:
        for message in messages:
            if message.get("role") != "assistant":
                continue
            for call in message.get("tool_calls") or []:
                function = call.get("function")
                if not isinstance(function, dict) or not isinstance(
                    function.get("arguments"), str
                ):
                    continue
                parsed = json.loads(function["arguments"])
                if not isinstance(parsed, dict):
                    raise ValueError(
                        "Assistant tool call function.arguments must be a JSON object."
                    )
                function["arguments"] = parsed
        return messages


CALCULATOR = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "Compute an arithmetic expression.",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "description": "The expression to evaluate",
                    "type": "string",
                }
            },
            "required": ["expression"],
        },
    },
}
WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Fetch current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}

TOOL_HISTORY = [
    {"role": "system", "content": "Call tools when needed."},
    {"role": "user", "content": "What is 2+2?"},
    {
        "role": "assistant",
        "content": "The answer is 4.",
        "reasoning_content": "Adding two small integers.",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "calculator",
                    # Wire form: a JSON *string*, normalized to an object
                    # below exactly like the serving path.
                    "arguments": '{"expression": "2+2"}',
                },
            }
        ],
    },
    {"role": "tool", "content": "4", "tool_call_id": "call_1"},
    {"role": "user", "content": "thanks"},
]

OVERRIDES = {"preserve_thinking": False, "reasoning_effort": "xhigh"}

CASES: dict[str, tuple[list[dict], list[dict] | None, dict]] = {
    # Server defaults only (plain chat, no per-request kwargs, no effort field).
    "plain_defaults": (
        [
            {"role": "system", "content": "You are Penny."},
            {"role": "user", "content": "Hello."},
        ],
        None,
        {
            "enable_thinking": True,
            "preserve_thinking": True,
            "reasoning_effort": "medium",
        },
    ),
    # Tool history; request kwargs override preserve_thinking and the effort
    # (xhigh beats the pinned medium default; enable_thinking stays defaulted).
    # Declarations are `Tool.model_dump()` values, as `_process_messages`
    # passes them for the default `auto` tool choice.
    "tool_history_overrides": (
        TOOL_HISTORY,
        [tool_dump(CALCULATOR)],
        {"enable_thinking": True, **OVERRIDES},
    ),
    # Same history with TWO advertised tools and a named tool choice:
    # `_process_messages` passes only the named tool's dump to the template
    # (the full list still drives parsing/validation).
    "tool_history_named_choice": (
        TOOL_HISTORY,
        [tool_dump(CALCULATOR)],
        {"enable_thinking": True, **OVERRIDES},
    ),
    # Explicit top-level reasoning_effort "none": the effort->toggle
    # normalization beats the pinned enable_thinking=true default.
    "explicit_effort_none": (
        [
            {"role": "user", "content": "Hello."},
        ],
        None,
        {
            "thinking": False,
            "enable_thinking": False,
            "preserve_thinking": True,
            "reasoning_effort": "none",
        },
    ),
    # The launcher tier raised: the same pinned defaults with reasoning_effort
    # rewritten to xhigh (PENNY_REASONING_EFFORT=xhigh), i.e. the server-side
    # xhigh default the Rust route must honor.
    "plain_defaults_xhigh": (
        [
            {"role": "system", "content": "You are Penny."},
            {"role": "user", "content": "Hello."},
        ],
        None,
        {
            "enable_thinking": True,
            "preserve_thinking": True,
            "reasoning_effort": "xhigh",
        },
    ),
    # A fine-grained numeric effort (protocol.ReasoningEffortType float arm,
    # lifted out of the typed field into the template kwargs): the template's
    # own tier parsing decides — the value must arrive verbatim, not 400.
    "plain_numeric_effort": (
        [
            {"role": "system", "content": "You are Penny."},
            {"role": "user", "content": "Hello."},
        ],
        None,
        {
            "thinking": True,
            "enable_thinking": True,
            "preserve_thinking": True,
            "reasoning_effort": 0.5,
        },
    ),
}


def render(messages, tools, kwargs) -> str:
    rendered, _indices = render_jinja_template(
        [normalize(json.loads(json.dumps(messages)))],
        tools=tools,
        chat_template=TEMPLATE,
        add_generation_prompt=True,
        **kwargs,
    )
    return rendered[0]


if __name__ == "__main__":
    out = {name: render(*case) for name, case in CASES.items()}
    for name, prompt in out.items():
        print(f"// {name}")
        print(json.dumps(prompt))
        print()
