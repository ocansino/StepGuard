import unittest

from scripts.analyze_processbench_math_challenge import (
    confidence_interval,
    mcnemar_exact_p_value,
    summarize_policy,
)


class ProcessBenchMathChallengeAnalysisTests(unittest.TestCase):
    def test_exact_mcnemar_handles_balanced_and_one_sided_transitions(self):
        self.assertEqual(mcnemar_exact_p_value(0, 0), 1.0)
        self.assertEqual(mcnemar_exact_p_value(1, 1), 1.0)
        self.assertAlmostEqual(mcnemar_exact_p_value(4, 0), 0.125)

    def test_confidence_interval_uses_percentile_interpolation(self):
        interval = confidence_interval([0.0, 1.0, 2.0, 3.0, 4.0], 0.5)
        self.assertEqual(interval, {"lower": 1.0, "upper": 3.0})

    def test_policy_summary_counts_transitions_and_acceptance(self):
        rows = [
            {
                "original_correct": False,
                "final_correct": True,
                "attempted": True,
                "accepted": True,
                "risk_reduction": 0.4,
            },
            {
                "original_correct": True,
                "final_correct": False,
                "attempted": True,
                "accepted": True,
                "risk_reduction": 0.2,
            },
            {
                "original_correct": True,
                "final_correct": True,
                "attempted": False,
                "accepted": False,
                "risk_reduction": 0.0,
            },
        ]
        summary = summarize_policy(rows)
        self.assertEqual(summary["original_correct"], 2)
        self.assertEqual(summary["final_correct"], 2)
        self.assertEqual(summary["wrong_to_correct"], 1)
        self.assertEqual(summary["correct_to_wrong"], 1)
        self.assertEqual(summary["accepted"], 2)
        self.assertAlmostEqual(summary["mean_risk_reduction"], 0.2)


if __name__ == "__main__":
    unittest.main()
