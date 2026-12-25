import unittest

import torch

from sglang.srt.speculative.dfly_utils import split_dfly_drafts_for_verify
from sglang.srt.speculative.dfly_worker_v2 import _block_accept_tokens

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestHy4DFlyVerify(unittest.TestCase):
    def test_inactive_slots_remain_unacceptable_but_never_index_embeddings(self):
        candidates, ids = split_dfly_drafts_for_verify(
            bonus_tokens=torch.tensor([2, 4]),
            draft_tokens=torch.tensor([[9, -1], [8, 7]]),
        )
        self.assertEqual(candidates.tolist(), [[2, 9, -1], [4, 8, 7]])
        self.assertEqual(ids.tolist(), [2, 9, 0, 4, 8, 7])

    def test_bonus_token_follows_only_accepted_prefix(self):
        rows = torch.tensor([[2, 9, -1], [4, 8, 7], [1, 2, 3]])
        tokens, lens = _block_accept_tokens(
            rows, torch.tensor([1, 2, 0]), torch.tensor([50, 51, 52])
        )
        self.assertEqual(lens.tolist(), [2, 3, 1])
        self.assertEqual(
            [row[:n].tolist() for row, n in zip(tokens, lens)],
            [[9, 50], [8, 7, 51], [52]],
        )


if __name__ == "__main__":
    unittest.main()
