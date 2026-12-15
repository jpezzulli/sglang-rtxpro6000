"""The native-MM launch gate's family selection (managers/rust_server.py).

``NATIVE_MM_FAMILIES`` decides which models the Rust pipeline serves natively;
for everything else ``native_mm_family_for`` must return ``None``, which
``RustServer.launch`` turns into a hard launch error. Pins that non-Qwen
multimodal models — Inkling being the in-tree case — keep their Python
processor and never match a native family, so growing the registry cannot
silently reroute them.
"""

import json
import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.multimodal_processor import (  # noqa: E402
    get_mm_processor_cls,
    import_processors,
)
from sglang.srt.managers.rust_server import native_mm_family_for  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def processor_cls_for(architecture, model_type):
    """Through the production selection, as `resolve_native_spec` calls it."""
    hf_config = SimpleNamespace(architectures=[architecture], model_type=model_type)
    return get_mm_processor_cls(hf_config, SimpleNamespace(model_impl="sglang"))


class TestNativeMmGate(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        import_processors("sglang.srt.multimodal.processors")

    def test_qwen_vl_resolves_its_family(self):
        cls = processor_cls_for("Qwen2_5_VLForConditionalGeneration", "qwen2_5_vl")
        family = native_mm_family_for(cls, "qwen2_5_vl")
        self.assertEqual(family and family.name, "qwen_vl")

    def test_flash_next_joins_the_qwen_vl_family(self):
        """Flash-Next reuses the Qwen image-only M-RoPE fast path, so it is
        eligible for the existing family rather than a new one — and it keeps
        the same processor class the family pins by identity."""
        from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor

        cls = processor_cls_for("Qwen4ExpForConditionalGeneration", "qwen4_exp")
        self.assertIs(cls, QwenVLImageProcessor)
        family = native_mm_family_for(cls, "qwen4_exp")
        self.assertEqual(family and family.name, "qwen_vl")
        # Its own text-only sub-config model type stays out of the image family.
        self.assertIsNone(native_mm_family_for(cls, "qwen4_exp_text"))

    def test_flash_next_spec_resolves_from_the_real_vision_config(self):
        """The rest of the launch gate, on the published Flash-Next processor
        config: every knob the Rust pipeline mirrors must resolve, and the spec
        it hands Rust must be the real geometry (no Rust extension needed)."""
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
            Qwen2VLImageProcessor,
        )

        from sglang.srt.managers.rust_server import NativeMmHost
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        # Fresh `size` dict: this HF `__init__` falls back to the class-level
        # `self.size` when `size` is absent, so `min_pixels`/`max_pixels` kwargs
        # would mutate defaults for every later test.
        image_processor = Qwen2VLImageProcessor(
            patch_size=16,
            merge_size=2,
            temporal_patch_size=2,
            size={"shortest_edge": 65536, "longest_edge": 16777216},
            image_mean=[0.5] * 3,
            image_std=[0.5] * 3,
        )
        publish(
            ServerArgs(
                model_path="dummy",
                mm_feature_transport="cpu",
                mm_process_config={},
            ),
            role="tokenizer",
        )
        self.addCleanup(reset_context)
        hf_config = SimpleNamespace(
            model_type="qwen4_exp",
            architectures=["Qwen4ExpForConditionalGeneration"],
            image_token_id=248056,
            vision_start_token_id=248053,
            vision_end_token_id=248054,
            video_token_id=248057,
            vision_config=SimpleNamespace(spatial_merge_size=2),
        )
        # Skip __init__ (it would build a processor); the gate reads only the
        # HF image processor off the wrapper.
        host = NativeMmHost.__new__(NativeMmHost)
        host.model_config = SimpleNamespace(hf_config=hf_config)
        host._processor = SimpleNamespace(image_processor=image_processor)
        host.server_args = SimpleNamespace(
            model_impl="sglang",
            skip_tokenizer_init=False,
        )
        spec = host.resolve_native_spec()
        self.assertIsNotNone(spec, "gate rejected the Flash-Next config")
        self.assertEqual(spec.family, "qwen_vl")
        self.assertFalse(spec.feature_shm)  # TP1 -> inline, not shm
        self.assertEqual(spec.resample, "aten_u8")  # the torchvision backend
        self.assertEqual(spec.image_token_id, 248056)
        self.assertEqual(spec.patch_size, 16)
        self.assertEqual(spec.merge_size, 2)
        self.assertEqual(spec.temporal_patch_size, 2)
        self.assertEqual((spec.min_pixels, spec.max_pixels), (65536, 16777216))
        self.assertEqual(spec.image_mean, (0.5, 0.5, 0.5))
        self.assertEqual(spec.feature_dim, 3 * 2 * 16 * 16)
        self.assertEqual(
            (spec.vision_start_token_id, spec.vision_end_token_id), (248053, 248054)
        )
        # The JSON the Rust `QwenVlSpec` deserializes: drain-only token ids stay
        # Python-side, everything else must be exactly the typed handoff's keys.
        self.assertEqual(
            json.loads(spec.rust_json()),
            {
                "family": "qwen_vl",
                "feature_shm": False,
                "image_token_id": 248056,
                "patch_size": 16,
                "merge_size": 2,
                "temporal_patch_size": 2,
                "min_pixels": 65536,
                "max_pixels": 16777216,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "resample": "aten_u8",
            },
        )

    def test_inkling_keeps_its_python_processor(self):
        from sglang.srt.multimodal.processors.inkling import InklingMultimodalProcessor

        cls = processor_cls_for("InklingForConditionalGeneration", "inkling_model")
        self.assertIs(cls, InklingMultimodalProcessor)
        self.assertIsNone(native_mm_family_for(cls, "inkling_model"))

    def test_family_requires_both_processor_and_model_type(self):
        qwen = processor_cls_for("Qwen2_5_VLForConditionalGeneration", "qwen2_5_vl")
        self.assertIsNone(native_mm_family_for(qwen, "inkling_model"))
        # Identity, not name: an override class must not match (the
        # SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE contract).
        impostor = type("QwenVLImageProcessor", (), {})
        self.assertIsNone(native_mm_family_for(impostor, "qwen2_5_vl"))


if __name__ == "__main__":
    unittest.main()
