import unittest

from scripts.analyze_unconditional_regeneration_control import (
    paired_comparison,
    summarize_outcomes,
)


class UnconditionalRegenerationControlTests(unittest.TestCase):
    def test_summarize_outcomes_counts_transitions(self):
        rows = [
            {"id": "a", "original_correct": False, "final_correct": True},
            {"id": "b", "original_correct": True, "final_correct": False},
            {"id": "c", "original_correct": True, "final_correct": True},
            {"id": "d", "original_correct": False, "final_correct": False},
        ]
        summary = summarize_outcomes(rows)
        self.assertEqual(summary["original_correct"], 2)
        self.assertEqual(summary["final_correct"], 2)
        self.assertEqual(summary["wrong_to_correct"], 1)
        self.assertEqual(summary["correct_to_wrong"], 1)
        self.assertEqual(summary["accuracy_delta"], 0.0)

    def test_paired_comparison_reports_second_minus_first(self):
        first = [
            {"id": "a", "final_correct": False},
            {"id": "b", "final_correct": True},
            {"id": "c", "final_correct": False},
            {"id": "d", "final_correct": True},
        ]
        second = [
            {"id": "a", "final_correct": True},
            {"id": "b", "final_correct": False},
            {"id": "c", "final_correct": True},
            {"id": "d", "final_correct": True},
        ]
        comparison = paired_comparison(first, second)
        self.assertEqual(comparison["second_only_correct"], 2)
        self.assertEqual(comparison["first_only_correct"], 1)
        self.assertEqual(comparison["accuracy_difference"], 0.25)


if __name__ == "__main__":
    unittest.main()
