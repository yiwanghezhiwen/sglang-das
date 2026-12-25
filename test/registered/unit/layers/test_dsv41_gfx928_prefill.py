import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import deepseek_v4_backend as backend

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestPagedPrefill(unittest.TestCase):
    def test_adjacent_requests_and_chunk_boundary(self):
        scores = torch.arange(192, dtype=torch.float32).repeat(257, 1)
        offsets = torch.full((257,), 63, dtype=torch.int32)
        lengths = torch.full((257,), 66, dtype=torch.int32)
        lengths[0] = 0
        lengths[-1] = 1
        result = backend._unpad_gfx928_logits(scores, offsets, lengths, 68)
        self.assertEqual(result.shape, (257, 68))
        self.assertTrue(torch.isneginf(result[0]).all())
        torch.testing.assert_close(result[1, :66], scores[1, 63:129])
        self.assertTrue(torch.isneginf(result[1, 66:]).all())
        self.assertEqual(result[-1, 0], 63)
        self.assertTrue(torch.isneginf(result[-1, 1:]).all())

    def test_candidate_blocks_are_not_requested_on_k100(self):
        with (
            patch.object(backend, "_is_hcu", True),
            patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(gcnArchName="gfx928:xnack+"),
            ),
        ):
            self.assertFalse(backend._hcu_candidate_logits_available())


if __name__ == "__main__":
    unittest.main()
