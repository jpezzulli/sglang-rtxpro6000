"""An explicit TOKENIZERS_PARALLELISM=true survives vision tokenizer init.

The launchers forced the variable false and `init_tokenizer_and_processor`
overwrote it again in the multimodal path, so the long-chat parallel prompt
encoder could never run on a vision profile. Unset and an explicit false must
still mean false, and every caller outside the one maintained architecture must
still be forced off.

Why the guard is that narrow: tokenizers reads the variable on every encode, and
`BaseMultimodalProcessor.cpu_executor` forks for ordinary feature transport, so a
worker forked after the parent's rayon pool ran deadlocks on its next batch
encode. Verified directly against the pinned tokenizers 0.22.2 build: the forked
child encodes and decodes and then hangs inside `encode_batch` (timeout) with the
variable explicitly true, and finishes serially when it is false or unset. Engine
workers start with spawn (`engine.py` sets the method with force=True) and the
only submitter to that fork pool on this base is `llava.py`, so the opt-in is
declared per processor and re-checked against the served architecture. Live
image-after-text and TTFT on hardware remain the next qualification.
"""

import asyncio
import concurrent.futures
import os
import sys
import unittest
import unittest.mock
import weakref
from pathlib import Path
from types import SimpleNamespace

from sglang.srt.managers import tokenizer_manager as tm
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

maybe_stub_sgl_kernel()
_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE / "multimodal/rust"))
sys.path.insert(0, str(_HERE / "multimodal/rust/qwen"))
from _fixtures import make_processor  # noqa: E402
from _mm_rust_utils import PROCESSOR_CONFIGS, image_bytes  # noqa: E402

from sglang.srt.entrypoints.openai import parallel_prompt_encode as ppe  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.multimodal.processors.llava import LlavaImageProcessor  # noqa: E402
from sglang.srt.multimodal.processors.paddleocr_vlm import (  # noqa: E402
    PaddleOCRVLImageProcessor,
)
from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor  # noqa: E402


def _view(processor_cls, architectures):
    """`processor_cls`'s real policy, read at the architectures it is served on.

    Built without running `__init__` (which would want a checkpoint): the guard is
    class data plus the served architecture, and this is the same method the
    manager calls.
    """
    view = processor_cls.__new__(processor_cls)
    view.hf_config = SimpleNamespace(architectures=list(architectures))
    return view


class _ForkedReplacement(QwenVLImageProcessor):
    """What `SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE` can install for a qualified
    architecture: a subclass that inherits the allowlist and never claims the
    fork-safety property for itself."""


class TestVisionInitPreservesTheOptIn(CustomTestCase):
    """The changed branch, at the boundary that used to erase the opt-in."""

    def _env_after_init(self, processor, env_value):
        serving = SimpleNamespace(
            skip_tokenizer_init=False,
            enable_dynamic_batch_tokenizer=False,
            tokenizer_path="dummy",
            tokenizer_mode="auto",
            tokenizer_backend="huggingface",
        )
        manager = SimpleNamespace(
            server_args=SimpleNamespace(),
            model_config=SimpleNamespace(is_multimodal=True, hf_config={}),
        )
        patches = (
            unittest.mock.patch.object(tm, "get_serving", lambda: serving),
            unittest.mock.patch.object(
                tm, "get_disagg", lambda: SimpleNamespace(language_model_only=False)
            ),
            unittest.mock.patch.object(tm, "import_processors", lambda *a, **k: None),
            unittest.mock.patch.object(
                tm, "get_processor_wrapper", lambda server_args: "hf-processor"
            ),
            unittest.mock.patch.object(
                tm, "determine_tensor_transport_mode", lambda: "cpu"
            ),
            unittest.mock.patch.object(
                tm, "get_mm_processor", lambda *a, **k: processor
            ),
            unittest.mock.patch.object(
                tm, "get_tokenizer_from_processor", lambda processor: "tokenizer"
            ),
        )
        with unittest.mock.patch.dict(os.environ), unittest.mock.patch.object(
            tm.envs,
            "SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE",
            SimpleNamespace(get=lambda: None),
        ):
            os.environ.pop("TOKENIZERS_PARALLELISM", None)
            if env_value is not None:
                os.environ["TOKENIZERS_PARALLELISM"] = env_value
            for patch in patches:
                patch.start()
            try:
                tm.TokenizerManager.init_tokenizer_and_processor(manager)
            finally:
                for patch in patches:
                    patch.stop()
            return os.environ.get("TOKENIZERS_PARALLELISM")

    def test_only_the_maintained_flash_next_identity_is_listed(self):
        """The list is the whole scope of the opt-in, so it is pinned by name:
        Flash-Next NVFP4, the architecture the setup and launch checks name for the
        maintained `next` profile. The deprecated 27B target is deliberately out."""
        self.assertEqual(
            QwenVLImageProcessor.tokenizer_parallelism_architectures,
            ("Qwen4ExpForConditionalGeneration",),
        )
        self.assertEqual(
            BaseMultimodalProcessor.tokenizer_parallelism_architectures, ()
        )

    def test_the_unsettled_default_and_an_explicit_false_stay_false(self):
        for arch in QwenVLImageProcessor.tokenizer_parallelism_architectures:
            for setting in (None, "false"):
                with self.subTest(arch=arch, setting=setting):
                    view = _view(QwenVLImageProcessor, [arch])
                    self.assertEqual(self._env_after_init(view, setting), "false")

    def test_an_explicit_true_survives_on_the_maintained_identity(self):
        for arch in QwenVLImageProcessor.tokenizer_parallelism_architectures:
            with self.subTest(arch=arch):
                view = _view(QwenVLImageProcessor, [arch])
                self.assertEqual(self._env_after_init(view, "true"), "true")

    def test_the_declaration_must_be_the_concrete_type_own(self):
        """The built-in processor keeps the opt-in; its subclass, on the same
        architecture, does not: inheriting the list is not claiming the property."""
        built_in = _view(QwenVLImageProcessor, ["Qwen4ExpForConditionalGeneration"])
        replacement = _view(_ForkedReplacement, ["Qwen4ExpForConditionalGeneration"])
        self.assertEqual(
            replacement.tokenizer_parallelism_architectures,
            QwenVLImageProcessor.tokenizer_parallelism_architectures,
        )
        self.assertTrue(built_in.preserves_tokenizer_parallelism())
        self.assertFalse(replacement.preserves_tokenizer_parallelism())
        self.assertEqual(self._env_after_init(replacement, "true"), "false")

    def test_other_routes_on_the_same_processor_still_force_false(self):
        """A subclass inherits the list, and a Qwen architecture that is not the
        maintained target inherits nothing: the served architecture has to match and
        the concrete type has to make the declaration itself, or the baseline
        override stands. That is what keeps the deprecated 27B profile, an external
        replacement registered for the Flash-Next architecture and every other
        multimodal caller behaving exactly as they do today."""
        cases = {
            "the deprecated 27B architecture": (
                QwenVLImageProcessor,
                ["Qwen3_5ForConditionalGeneration"],
            ),
            "an external replacement on the qualified architecture": (
                _ForkedReplacement,
                ["Qwen4ExpForConditionalGeneration"],
            ),
            "another qwen vision architecture": (
                QwenVLImageProcessor,
                ["Qwen2VLForConditionalGeneration"],
            ),
            "a qwen subclass with its own architecture": (
                PaddleOCRVLImageProcessor,
                ["PaddleOCRVLForConditionalGeneration"],
            ),
            "the processor that forks cpu workers": (
                LlavaImageProcessor,
                ["LlavaQwenForCausalLM"],
            ),
        }
        for name, (processor_cls, architectures) in cases.items():
            with self.subTest(name):
                view = _view(processor_cls, architectures)
                self.assertFalse(view.preserves_tokenizer_parallelism())
                self.assertEqual(self._env_after_init(view, "true"), "false")


# What this process was handed, taken before any case can pin its own values.
_AMBIENT = {
    name: os.environ.get(name)
    for name in (
        "TOKENIZERS_PARALLELISM",
        "SGLANG_PARALLEL_PROMPT_ENCODE",
        "SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS",
    )
}
_AMBIENT_FLAGS = {
    name: getattr(envs, name).get()
    for name in (
        "SGLANG_PARALLEL_PROMPT_ENCODE",
        "SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS",
    )
}
sys.path.insert(0, str(_HERE / "entrypoints" / "openai"))
import test_parallel_prompt_encode as encode_fixture  # noqa: E402


class TestImageAfterParallelEncode(CustomTestCase):
    """The two offline halves of the claim, kept apart and labelled as such.

    `_plans` and `_parallel_ok` are process-wide and sticky, and the encoder's two
    settings can be inherited from the ambient environment, so every case swaps the
    plan cache, pins the probe and the settings with restore-on-exit contexts, and
    rebuilds the batch itself: the branch assertions below are about the chunked
    path running, never about how long it took.
    """

    def setUp(self):
        self.addCleanup(setattr, ppe, "_plans", ppe._plans)
        ppe._plans = weakref.WeakKeyDictionary()
        self.addCleanup(setattr, ppe, "_parallel_ok", ppe._parallel_ok)
        ppe._parallel_ok = True
        # Pinned rather than inherited, and handed back exactly as found (an unset
        # variable stays unset), so a runner that exports its own opt-out cannot
        # quietly turn the branch assertions below into fallback checks.
        self.enterContext(envs.SGLANG_PARALLEL_PROMPT_ENCODE.override(True))
        self.enterContext(envs.SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS.override(1024))
        self.enterContext(
            unittest.mock.patch.dict(os.environ, {"TOKENIZERS_PARALLELISM": "true"})
        )
        self.tokenizer = encode_fixture._tokenizer()
        self.backend = self.tokenizer._tokenizer
        turn = "the quick brown fox jumps over the lazy dog, " * 50  # ~2.4 kB
        self.text = "".join(
            f"<|user|>\n{turn}\n<|assistant|>\n{turn}\n" for _ in range(14)
        )

    def test_the_settings_under_test_are_pinned_not_inherited(self):
        """The cases below are only meaningful if the gate is the pinned one."""
        self.assertTrue(envs.SGLANG_PARALLEL_PROMPT_ENCODE.get())
        self.assertEqual(envs.SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS.get(), 1024)
        self.assertGreater(
            len(self.text), envs.SGLANG_PARALLEL_PROMPT_ENCODE.get() and 1024
        )
        self.assertEqual(os.environ["TOKENIZERS_PARALLELISM"], "true")

    def _batch(self, texts):
        return [encoding.ids for encoding in self.backend.encode_batch(texts)]

    def test_the_multi_turn_prompt_really_takes_the_chunked_branch(self):
        """Without this the id comparison below could pass on a single encode."""
        self.assertGreater(
            len(self.text), envs.SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS.get()
        )
        plan = ppe._plan_for(self.tokenizer)
        self.assertIsNotNone(plan)
        chunks = ppe.split_prompt(self.text, plan[2], plan[3], plan[4])
        self.assertGreaterEqual(len(chunks), 4, "added tokens must delimit chunks")
        self.assertLessEqual(max(map(len, chunks)), len(self.text) // 2)
        real_batch = self.backend.encode_batch
        reference = self.tokenizer.encode(self.text)
        with unittest.mock.patch.object(
            self.backend, "encode_batch", wraps=real_batch
        ) as batch:
            ids = ppe.parallel_prompt_encode(self.tokenizer, self.text, {})
        self.assertEqual(batch.call_count, 1, "one batch call carries every chunk")
        self.assertEqual(len(batch.call_args.args[0]), len(chunks))
        self.assertFalse(batch.call_args.kwargs["add_special_tokens"])
        self.assertEqual(ids, reference)

    def test_an_image_after_a_real_rayon_batch_forks_no_worker(self):
        """Fork-safety half: warm the actual rayon batch (the call that deadlocks
        in a child forked after it), then run one image through the Qwen vision
        processor the maintained profile selects, and show the fork-context pool
        was never populated. No checkpoint, no GPU, no server: live
        image-after-text and TTFT on hardware are still to be qualified."""
        self._batch(ppe.split_prompt(self.text, *ppe._plan_for(self.tokenizer)[2:5]))
        processor = make_processor(self, PROCESSOR_CONFIGS["qwen2_5_vl"])
        self.addCleanup(processor.shutdown)
        output = asyncio.run(
            asyncio.wait_for(
                processor.process_mm_data_async(
                    image_data=[image_bytes(64, 64)],
                    input_text=[1, 2, 3],
                    request_obj=SimpleNamespace(
                        video_data=None, audio_data=None, rid="opt-in"
                    ),
                ),
                timeout=120,
            )
        )
        self.assertEqual(len(output.mm_items), 1)
        self.assertEqual(processor.cpu_executor._processes, {})
        self.assertIsInstance(
            processor.io_executor, concurrent.futures.ThreadPoolExecutor
        )
        self.assertEqual(os.environ["TOKENIZERS_PARALLELISM"], "true")


class TestTheRunLeavesTheAmbientSettingsAlone(CustomTestCase):
    """Defined last, so it runs after the cases that pin the settings: what the
    process started with is what it hands to the next file, an explicitly unset
    variable included. Without the restore-on-exit contexts a runner that exports
    its own `SGLANG_PARALLEL_PROMPT_ENCODE=0` or `TOKENIZERS_PARALLELISM=false`
    would find those choices gone by the time this module finished."""

    def test_the_ambient_values_are_back(self):
        for name, expected in _AMBIENT.items():
            with self.subTest(name=name):
                self.assertEqual(os.environ.get(name), expected)
        for name, expected in _AMBIENT_FLAGS.items():
            with self.subTest(flag=name):
                self.assertEqual(getattr(envs, name).get(), expected)


if __name__ == "__main__":
    unittest.main()
