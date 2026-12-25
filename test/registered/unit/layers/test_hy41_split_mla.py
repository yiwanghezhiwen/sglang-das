import unittest

import torch

from unittest.mock import patch
from sglang.srt.layers.attention.dsa import hcu_hy4_split_mla as mla

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestHy4SplitMLA(unittest.TestCase):
    def _eligible(
        self, width=656, dtype=torch.uint8, rows=2, topk=2560, heads=8, rope_rows=None
    ):
        with (
            patch.object(mla, "_USE_SPLIT_K", True),
            patch.object(mla, "_SPLIT_K_MAX_ROWS", 192),
            torch.device("meta"),
        ):
            return mla.can_use_hy4_split_mla(
                torch.empty(rows, heads, 512, dtype=torch.bfloat16),
                torch.empty(
                    rows if rope_rows is None else rope_rows,
                    heads,
                    64,
                    dtype=torch.bfloat16,
                ),
                torch.empty(32, 1, width, dtype=dtype),
                torch.empty(rows, topk, dtype=torch.int32),
            )

    def test_supported_cache_formats(self):
        self.assertTrue(self._eligible())
        self.assertTrue(self._eligible(width=576, dtype=torch.bfloat16))

    def test_reject_mismatched_or_oversized_views(self):
        for opts in (
            dict(width=640),
            dict(width=128, dtype=torch.bfloat16),
            dict(rows=0),
            dict(rows=193),
            dict(topk=2561),
            dict(heads=17),
            dict(rope_rows=1),
        ):
            self.assertFalse(self._eligible(**opts))


if __name__ == "__main__":
    unittest.main()
