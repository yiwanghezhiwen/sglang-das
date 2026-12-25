import unittest


from sglang.srt.configs.hy_v4_flash import _normalize_quantization_config

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestFlashQuantization(unittest.TestCase):
    def test_fused_projection_exclusions_follow_the_model_layout(self):
        ignored = [
            "language_model.model.layers.1.mlp.gate_proj",
            "language_model.model.layers.1.mlp.up_proj",
            "vit.layers.0.proj",
        ]
        config = {"modules_to_not_convert": ignored.copy()}
        result = _normalize_quantization_config(config)
        self.assertEqual(
            result["modules_to_not_convert"],
            [
                "layers.1.mlp.gate_proj",
                "layers.1.mlp.gate_up_proj",
                "layers.1.mlp.up_proj",
            ],
        )
        self.assertEqual(config["modules_to_not_convert"], ignored)

    def test_quantized_indexer_keys_and_absent_quantization(self):
        self.assertIsNone(_normalize_quantization_config(None))
        result = _normalize_quantization_config(
            {"modules_to_not_convert": ["layers.7.compressed_indexer.k_proj"]}
        )
        self.assertEqual(result["modules_to_not_convert"], ["layers.7.indexer.k_proj"])


if __name__ == "__main__":
    unittest.main()
