"""Text-only prompt-id reuse on Flash-Next (CPU, no engine).

`OpenAIServingChat._apply_jinja_template` renders the chat template and encodes
it once. Before this change it then *decoded* those ids whenever the served
model was multimodal-capable, and both OpenAI adapters passed the text to
TokenizerManager, which encoded the whole prompt a second time. The reused ids
have to be the ids the old route produced, so each test compares what the engine
receives against `old_route_ids()` from the same tokenizer.
"""

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

import asyncio
import unittest
from unittest.mock import Mock

from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    ResponsesRequest,
)
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.entrypoints.openai.serving_responses import OpenAIServingResponses
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

FLASH_NEXT_ARCH = "Qwen4ExpForConditionalGeneration"
OTHER_MM_ARCH = "Qwen3VLForConditionalGeneration"
MODEL_PATH = "Qwen/Qwen3.8-Flash-Next"

MESSAGES = [
    {"role": "system", "content": "Be terse."},
    {"role": "user", "content": "Two round trips?"},
    {"role": "assistant", "content": "One is enough."},
    {"role": "user", "content": "Prove it."},
]

WEATHER_TOOL = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": {"type": "object"}},
}

IMAGE_MESSAGE = {
    "role": "user",
    "content": [
        {"type": "text", "text": "What is in this image?"},
        {"type": "image_url", "image_url": {"url": "http://x/y.png"}},
    ],
}


class FakeTokenizer:
    """Reversible char-code tokenizer with the HF-shaped API of both routes.

    `adds_specials` stands in for a tokenizer whose plain encode prepends BOS,
    one of the two reasons the round trip cannot be skipped.
    """

    bos_token_id = None
    chat_template = "{{ msg.content }}"

    def __init__(self, adds_specials=False):
        self.adds_specials = adds_specials
        self.decode_calls = 0

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=True,
        tools=None,
        return_dict=False,
        **kwargs,
    ):
        def text(content):
            if not content:
                return ""
            if isinstance(content, list):
                return "".join(
                    (
                        part.get("text", part.get("type", ""))
                        if isinstance(part, dict)
                        else str(part)
                    )
                    for part in content
                )
            return str(content)

        blocks = []
        for message in messages:
            block = "<|%s|>%s" % (message["role"], text(message.get("content")))
            if message.get("reasoning_content"):
                block += "<|thinking|>%s" % message["reasoning_content"]
            blocks.append(block)
        if tools:
            blocks.append("<|tools|>" + ",".join(t["function"]["name"] for t in tools))
        if add_generation_prompt:
            blocks.append("<|assistant|>")
        return "".join(blocks)

    def encode(self, text, add_special_tokens=True):
        ids = [ord(char) for char in text]
        return [1_000_000, *ids] if self.adds_specials and add_special_tokens else ids

    def __call__(self, text, **kwargs):
        """What TokenizerManager._tokenize_texts calls for a text prompt."""
        texts = [text] if isinstance(text, str) else list(text)
        return {"input_ids": [self.encode(t) for t in texts]}

    def decode(self, ids):
        self.decode_calls += 1
        return "".join(chr(i) for i in ids)

    def old_route_ids(self, ids):
        """The ids the engine used to get: decode here, TokenizerManager re-encodes."""
        return self("".join(chr(i) for i in ids))["input_ids"][0]

    def text_of(self, ids):
        return "".join(chr(i) for i in ids)


class FakeTokenizerManager:
    def __init__(
        self,
        tokenizer,
        architectures=(FLASH_NEXT_ARCH,),
        is_multimodal=True,
        tokenizer_path=None,
    ):
        self.tokenizer = tokenizer
        self.model_config = Mock(is_multimodal=is_multimodal)
        self.model_config.hf_config = Mock(
            architectures=list(architectures), model_type="qwen4_exp"
        )
        self.server_args = Mock(
            model_path=MODEL_PATH,
            tokenizer_path=tokenizer_path,
            revision=None,
            enable_cache_report=False,
            tool_call_parser=None,
            reasoning_parser=None,
            stream_response_default_include_usage=False,
            default_chat_template_kwargs=None,
            trust_request_chat_template=False,
        )
        self.model_path = MODEL_PATH
        self.served_model_name = "flash-next"
        self._config_overrides = {}
        self.generate_request = Mock()
        self.create_abort_task = Mock()
        self.request_logger = Mock(log_requests=False, log_requests_level=0)

    def config_value(self, name):
        if name in self._config_overrides:
            return self._config_overrides[name]
        return getattr(self.server_args, name)


class FakeTemplateManager:
    chat_template_name = None  # -> jinja path
    jinja_template_content_format = "openai"
    completion_template_name = None
    reasoning_config = None
    force_reasoning = False


def serve_chat(tokenizer, **manager_kwargs):
    manager = FakeTokenizerManager(tokenizer, **manager_kwargs)
    return OpenAIServingChat(manager, FakeTemplateManager())


def serve_responses(tokenizer, **manager_kwargs):
    return OpenAIServingResponses(
        FakeTokenizerManager(tokenizer, **manager_kwargs), FakeTemplateManager()
    )


class PromptIdsTestCase(unittest.TestCase):
    """Shared assertions for the Chat and Responses adapters."""

    def setUp(self):
        self.tokenizer = FakeTokenizer()

    def tokenizer_for(self, kwargs):
        return FakeTokenizer(adds_specials=kwargs.pop("adds_specials", False))

    def assert_reuses_ids(self, result, adapted=None, *, rendered):
        self.assertTrue(result.prompt_ids_reusable)
        self.assertEqual(result.prompt, "")  # the redundant decode is gone
        self.assertEqual(
            result.prompt_ids, self.tokenizer.old_route_ids(result.prompt_ids)
        )
        prompt = self.tokenizer.text_of(result.prompt_ids)
        for marker in rendered if isinstance(rendered, tuple) else (rendered,):
            self.assertIn(marker, prompt)
        self.assertEqual(self.tokenizer.decode_calls, 0)
        if adapted is not None:
            self.assertIsInstance(adapted, GenerateReqInput)
            self.assertEqual(adapted.input_ids, result.prompt_ids)
            self.assertFalse(adapted.text)

    def assert_keeps_text_route(self, result, adapted):
        self.assertFalse(result.prompt_ids_reusable)
        self.assertTrue(result.prompt)
        self.assertIsNone(adapted.input_ids)
        self.assertEqual(adapted.text, result.prompt)


class TestChatPromptIds(PromptIdsTestCase):
    def _request(self, **kwargs):
        kwargs.setdefault("messages", list(MESSAGES))
        return ChatCompletionRequest(model="flash-next", **kwargs)

    def _adapted(self, chat, request):
        adapted, _ = chat._convert_to_internal_request(request, Mock(headers={}))
        return adapted

    def test_text_only_multi_turn_sends_ids(self):
        chat = serve_chat(self.tokenizer)
        result = chat._process_messages(self._request(), is_multimodal=True)
        adapted = self._adapted(chat, self._request())
        self.assert_reuses_ids(
            result, adapted, rendered="<|user|>Prove it.<|assistant|>"
        )

    def test_tools_and_reasoning_send_ids(self):
        chat = serve_chat(self.tokenizer)
        request = self._request(
            messages=[
                MESSAGES[0],
                MESSAGES[1],
                {**MESSAGES[2], "reasoning_content": "why"},
                MESSAGES[3],
            ],
            tools=[WEATHER_TOOL],
            reasoning_effort="low",
        )
        result = chat._process_messages(request, is_multimodal=True)
        adapted = self._adapted(chat, request)
        self.assert_reuses_ids(
            result,
            adapted,
            rendered=("<|thinking|>why", "<|tools|>get_weather<|assistant|>"),
        )

    def test_continue_final_message_keeps_text_route(self):
        """The prefix is encoded on its own, so joined text and concatenated ids
        need not agree (reproduced on Orca with a newline prefix: [271] against
        [198, 198]). Continuations keep the existing route."""
        chat = serve_chat(self.tokenizer)
        for prefix in ("\n\nSure", ""):
            with self.subTest(prefix=prefix):
                request = self._request(
                    messages=[*MESSAGES, {"role": "assistant", "content": prefix}],
                    continue_final_message=True,
                )
                result = chat._process_messages(request, is_multimodal=True)
                self.assert_keeps_text_route(
                    result,
                    self._adapted(
                        chat,
                        self._request(
                            messages=[
                                *MESSAGES,
                                {"role": "assistant", "content": prefix},
                            ],
                            continue_final_message=True,
                        ),
                    ),
                )

    def test_real_media_keeps_text_route_and_dispatches(self):
        chat = serve_chat(self.tokenizer)
        request = self._request(messages=[*MESSAGES, IMAGE_MESSAGE])
        result = chat._process_messages(request, is_multimodal=True)
        adapted = self._adapted(chat, request)
        self.assert_keeps_text_route(result, adapted)
        self.assertEqual(len(adapted.image_data), 1)
        self.assertGreater(self.tokenizer.decode_calls, 0)

    def test_explicit_input_ids_are_untouched(self):
        chat = serve_chat(self.tokenizer)
        adapted = self._adapted(chat, self._request(input_ids=[101, 102, 103]))
        self.assertEqual(adapted.input_ids, [101, 102, 103])
        self.assertFalse(adapted.text)
        self.assertEqual(self.tokenizer.decode_calls, 0)

    def test_unqualified_deployments_keep_text_route(self):
        for name, kwargs in (
            ("other multimodal arch", dict(architectures=[OTHER_MM_ARCH])),
            ("swapped tokenizer", dict(tokenizer_path="/models/other-tokenizer")),
            ("tokenizer matching model path", dict(tokenizer_path=MODEL_PATH)),
            ("bos-adding tokenizer", dict(adds_specials=True)),
        ):
            with self.subTest(case=name):
                chat = serve_chat(self.tokenizer_for(kwargs), **kwargs)
                result = chat._process_messages(self._request(), is_multimodal=True)
                # The matching tokenizer_path is a no-op, so that case still qualifies.
                expected = name == "tokenizer matching model path"
                self.assertEqual(result.prompt_ids_reusable, expected)
                if not expected:
                    self.assertTrue(result.prompt)

    def test_text_only_model_route_is_unchanged(self):
        chat = serve_chat(self.tokenizer, is_multimodal=False)
        result = chat._process_messages(self._request(), is_multimodal=False)
        # That route never decoded the prompt, so it has nothing to mark.
        self.assertFalse(result.prompt_ids_reusable)
        adapted = self._adapted(chat, self._request())
        self.assertEqual(adapted.input_ids, result.prompt_ids)


class TestResponsesPromptIds(PromptIdsTestCase):
    def _request(self, **kwargs):
        kwargs.setdefault("input", "Prove it.")
        return ResponsesRequest(model="flash-next", **kwargs)

    def _prompts(self, responses, request):
        _, request_prompts, engine_prompts, result = asyncio.run(
            responses._make_request(request, None, self.tokenizer)
        )
        return request_prompts, engine_prompts, result

    def test_text_only_input_sends_ids(self):
        responses = serve_responses(self.tokenizer)
        prompts, engine_prompts, result = self._prompts(
            responses, self._request(instructions="Be terse.")
        )
        self.assertEqual(prompts, [result.prompt_ids])
        self.assertEqual(engine_prompts, [result.prompt_ids])
        self.assert_reuses_ids(result, rendered="<|user|>Prove it.<|assistant|>")

    def test_media_input_keeps_text_route(self):
        responses = serve_responses(self.tokenizer)
        request = self._request(
            input=[
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "And this?"},
                        {
                            "type": "input_image",
                            "role": "user",
                            "image_url": "http://x/y.png",
                        },
                    ],
                }
            ]
        )
        request_prompts, engine_prompts, result = self._prompts(responses, request)
        self.assertFalse(result.prompt_ids_reusable)
        self.assertEqual(request_prompts, [result.prompt])
        self.assertEqual(engine_prompts, [result.prompt])
        self.assertEqual(len(result.image_data), 1)
        self.assertGreater(self.tokenizer.decode_calls, 0)

    def test_unqualified_deployments_keep_text_route(self):
        for name, kwargs in (
            ("other multimodal arch", dict(architectures=[OTHER_MM_ARCH])),
            ("swapped tokenizer", dict(tokenizer_path="/models/other-tokenizer")),
            ("bos-adding tokenizer", dict(adds_specials=True)),
        ):
            with self.subTest(case=name):
                responses = serve_responses(self.tokenizer_for(kwargs), **kwargs)
                _, _, result = self._prompts(responses, self._request())
                self.assertFalse(result.prompt_ids_reusable)
                self.assertTrue(result.prompt)


if __name__ == "__main__":
    unittest.main()
