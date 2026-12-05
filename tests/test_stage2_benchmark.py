import unittest

import numpy as np

from scripts.benchmark_stage2 import metrics, train_head
from scripts.stage2_dataset import synthetic_cases


class RankingBenchmarkTests(unittest.TestCase):
    def test_hit_at_second_position(self):
        ndcg, mrr = metrics([1, 0, 0], [1, 0, 2])
        self.assertAlmostEqual(ndcg, 0.6309297536)
        self.assertEqual(mrr, 0.5)

    def test_training_and_test_do_not_share_equipment_or_queries(self):
        cases = synthetic_cases()
        train = [case for case in cases if case.split == "train"]
        test = [case for case in cases if case.split == "test"]
        self.assertEqual(sum(len(case.relevance) for case in train), 960)
        self.assertEqual(sum(len(case.relevance) for case in test), 240)
        self.assertFalse({case.question for case in train} & {case.question for case in test})
        self.assertFalse({p for case in train for p in case.passages} & {p for case in test for p in case.passages})
        self.assertTrue(all(sum(case.relevance) == 1 for case in cases))

    def test_supervised_head_can_learn_signal_missing_from_generic_scores(self):
        rows = [{"features": [[0, 0.5, 1, 0], [0, 0.5, 0, 0]], "relevance": [1, 0]}]
        weights = train_head(rows)
        self.assertTrue(np.isfinite(weights).all())
        self.assertGreater(weights[2], 0)
