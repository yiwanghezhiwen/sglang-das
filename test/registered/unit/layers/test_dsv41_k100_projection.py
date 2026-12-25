import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.gemm.dsv41_int8 import _use_k100_projection

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestK100Projection(unittest.TestCase):
    def _eligible(self, rows, device="gfx928", flag="1", **kwargs):
        x = SimpleNamespace(
            shape=(rows, 1, 4096), is_cuda=True, dtype=torch.bfloat16, device=0
        )
        args = dict(
            groups=1,
            rank=1024,
            output_dtype=torch.bfloat16,
            group_major=False,
            tile_n=None,
            algo_rank=None,
        )
        with (
            patch.dict("os.environ", {"SGLANG_HCU_K100_WO_A": flag}),
            patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(gcnArchName=device),
            ),
        ):
            return _use_k100_projection(x, **(args | kwargs))

    def test_measured_shapes_only(self):
        for rows in (1, 64, 512, 8192):
            self.assertTrue(self._eligible(rows))
        for rows in (0, 65, 513, 8193):
            self.assertFalse(self._eligible(rows))

    def test_disabled_other_architecture_and_explicit_tuning(self):
        for opts in (
            dict(flag="0"),
            dict(device="gfx936"),
            dict(tile_n=16),
            dict(algo_rank=0),
            dict(group_major=True),
            dict(rank=512),
            dict(output_dtype=torch.float16),
        ):
            self.assertFalse(self._eligible(8, **opts))


if __name__ == "__main__":
    unittest.main()
