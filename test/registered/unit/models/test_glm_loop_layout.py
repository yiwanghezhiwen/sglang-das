import unittest

import torch

from types import SimpleNamespace
from sglang.srt.configs.glm_loop import (
    _expand_exclusion_name,
    resolve_glm_loop_layout,
)
from sglang.srt.models.glm_loop import (
    alias_module_parameters,
    remap_glm_loop_weight_name,
)

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestLoopLayout(unittest.TestCase):
    def setUp(self):
        self.config = SimpleNamespace(
            model_type="glm_loop_text",
            loop_prelude_layers=1,
            loop_layers=2,
            loop_cycles=3,
            loop_coda_layers=1,
        )
        self.layout = resolve_glm_loop_layout(self.config)

    def test_physical_layers_and_exclusions_expand_together(self):
        self.assertEqual(self.layout.effective_to_physical, (0, 1, 2, 1, 2, 1, 2, 3))
        self.assertEqual(self.layout.alias_pairs, ((3, 1), (4, 2), (5, 1), (6, 2)))
        self.assertEqual(
            _expand_exclusion_name(
                "model.language_model.layers.1.self_attn", self.layout
            ),
            [f"model.layers.{i}.self_attn" for i in (1, 3, 5)],
        )
        self.assertEqual(
            remap_glm_loop_weight_name("model.layers.3.weight", self.layout),
            "model.layers.7.weight",
        )
        self.assertIsNone(
            remap_glm_loop_weight_name("model.layers.4.weight", self.layout)
        )

    def test_late_cycles_share_parameters(self):
        first = torch.nn.Sequential(torch.nn.Linear(2, 3))
        later = torch.nn.Sequential(torch.nn.Linear(2, 3))
        alias_module_parameters(later, first)
        self.assertIs(later[0].weight, first[0].weight)
        self.assertIs(later[0].bias, first[0].bias)

    def test_coda_required_and_regular_models_untouched(self):
        self.config.loop_coda_layers = 0
        with self.assertRaises(ValueError):
            resolve_glm_loop_layout(self.config)
        self.assertIsNone(resolve_glm_loop_layout(SimpleNamespace(model_type="other")))


if __name__ == "__main__":
    unittest.main()
