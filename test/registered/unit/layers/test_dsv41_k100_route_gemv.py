import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.moe import fused_moe_triton_kernels as ops

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestK100RouteGemv(unittest.TestCase):
    def _eligible(
        self, rows=8, down=False, arch="gfx928", enabled="1", channels=1, experts=384
    ):
        top_k, n, k = (1, 5120, 288) if down else (6, 576, 5120)
        m = rows * 6 // top_k
        a = SimpleNamespace(
            is_cuda=True,
            device=0,
            dtype=torch.int8,
            shape=(m, k),
            is_contiguous=lambda: True,
        )
        with (
            patch.dict("os.environ", {"SGLANG_HCU_K100_ROUTE_GEMV": enabled}),
            patch.object(ops, "_is_hcu", True),
            patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(gcnArchName=arch),
            ),
            torch.device("meta"),
        ):
            return ops._use_k100_route_gemv(
                a,
                torch.empty(experts, n, k // 2, dtype=torch.uint8),
                torch.empty(rows, 6, n, dtype=torch.bfloat16),
                torch.empty(m, 1),
                torch.empty(experts, n, channels),
                torch.empty(rows, 6, dtype=torch.int32),
                top_k,
            )

    def test_both_expert_projections(self):
        self.assertTrue(self._eligible(1))
        self.assertTrue(self._eligible(48, down=True))

    def test_no_dispatch_outside_exact_shapes(self):
        for opts in (
            dict(enabled="0"),
            dict(rows=0),
            dict(rows=49),
            dict(channels=2),
            dict(arch="gfx938"),
            dict(experts=512),
        ):
            self.assertFalse(self._eligible(**opts))


if __name__ == "__main__":
    unittest.main()
