from __future__ import annotations

import math
import unittest

from scripts.analyze_selective_routing import (
    discrete_interval,
    exact_random_net_distribution,
    summarize_selected,
    threshold_budget_curve,
)


class SelectiveRoutingAnalysisTests(unittest.TestCase):
    def test_exact_random_distribution_matches_enumerable_population(self) -> None:
        distribution = exact_random_net_distribution(
            corrections=2, regressions=1, neutral=1, budget=2
        )

        self.assertTrue(math.isclose(sum(distribution.values()), 1.0))
        self.assertEqual(
            distribution, {-1: 1 / 6, 0: 2 / 6, 1: 2 / 6, 2: 1 / 6}
        )
        expected_net = sum(net * probability for net, probability in distribution.items())
        self.assertTrue(math.isclose(expected_net, 0.5))

    def test_discrete_interval_uses_equal_tailed_quantiles(self) -> None:
        distribution = {-1: 0.02, 0: 0.48, 1: 0.48, 2: 0.02}

        self.assertEqual(discrete_interval(distribution, 0.95), {"lower": 0, "upper": 1})

    def test_summarize_selected_applies_only_selected_regenerations(self) -> None:
        records = [
            {"id": "a", "original_correct": False, "regenerated_correct": True},
            {"id": "b", "original_correct": True, "regenerated_correct": False},
            {"id": "c", "original_correct": False, "regenerated_correct": True},
        ]

        summary = summarize_selected(records, [True, False, False])

        self.assertEqual(summary["generation_calls"], 1)
        self.assertEqual(summary["original_correct"], 1)
        self.assertEqual(summary["final_correct"], 2)
        self.assertEqual(summary["wrong_to_correct"], 1)
        self.assertEqual(summary["correct_to_wrong"], 0)

    def test_threshold_curve_reports_random_and_oracle_comparators(self) -> None:
        records = [
            {"id": "a", "original_correct": False, "regenerated_correct": True, "transition": 1, "max_risk": 0.9},
            {"id": "b", "original_correct": True, "regenerated_correct": False, "transition": -1, "max_risk": 0.8},
            {"id": "c", "original_correct": False, "regenerated_correct": False, "transition": 0, "max_risk": 0.1},
            {"id": "d", "original_correct": True, "regenerated_correct": True, "transition": 0, "max_risk": 0.0},
        ]

        row = threshold_budget_curve(records, [0.5])[0]

        self.assertEqual(row["generation_calls"], 2)
        self.assertEqual(row["wrong_to_correct"], 1)
        self.assertEqual(row["correct_to_wrong"], 1)
        self.assertEqual(row["final_accuracy"], 0.5)
        self.assertEqual(row["random_expected_accuracy"], 0.5)
        self.assertEqual(row["oracle_routing_accuracy"], 0.75)


if __name__ == "__main__":
    unittest.main()
