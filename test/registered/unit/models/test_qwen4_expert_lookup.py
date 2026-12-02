import unittest

from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.models.qwen4_exp import _expert_params_mapping_lookup
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestQwen4ExpertLookup(CustomTestCase):
    def test_matches_stock_scan(self):
        table = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=64,
        )
        lut = {mapping[1]: mapping for mapping in table}

        def stock_scan(name):
            return next((m for m in table if m[1] in name), None)

        names = [
            f"model.layers.{layer}.mlp.experts.{expert}.{weight}.weight"
            for layer in range(12)
            for expert in range(64)
            for weight in ("gate_proj", "down_proj", "up_proj")
        ]
        names += [
            # single "experts." occurrences the helper may resolve directly
            "visual.blocks.mlp.experts.0.up_proj.weight",
            "model.layers.5.mlp.experts.42.down_proj.weight_scale",
            "nexperts.11.up_proj.weight",
        ]
        for name in names:
            hit = _expert_params_mapping_lookup(name, lut)
            self.assertIsNotNone(hit, name)
            self.assertEqual(hit, stock_scan(name), name)

        # Ambiguous or unusual names: the helper must decline so the caller
        # keeps the stock linear scan (which may still match, e.g. the first
        # substring hit for the two-occurrence name below).
        for name in [
            "mlp.experts.3.gate_proj.experts.7.gate_proj.weight",
            "mlp.experts.999.gate_proj.weight",
            "mlp.experts.abc.down_proj.weight",
            "mlp.experts.7.gate_proj",
            "mlp.experts.gate_up_proj",
        ]:
            self.assertIsNone(_expert_params_mapping_lookup(name, lut), name)


if __name__ == "__main__":
    unittest.main()
