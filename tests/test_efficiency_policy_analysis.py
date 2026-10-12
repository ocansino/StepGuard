import unittest

from scripts.analyze_efficiency_policies import (
    analyze_answer_change_only_judging,
    apply_risk_margin_rows,
    estimate_retained_judge_usage,
)


def source(record_id, original_answer, candidate_answer, improvement, judge=None):
    return {
        "id": record_id,
        "task": "math",
        "question": "What is 1+1?",
        "model_trace": "Step 1: Add the values.",
        "model_answer": original_answer,
        "gold_answer": "2",
        "candidate_pool": {
            "original_score": {"risks": [0.8]},
            "proposals": [
                {
                    "parent_trace": "Step 1: Add the values.",
                    "parent_answer": original_answer,
                    "candidate_trace": "Step 1: Compute 1+1.",
                    "candidate_answer": candidate_answer,
                    "candidate_score": {"risks": [0.1]},
                    "old_avg_risk": 0.8,
                    "new_avg_risk": 0.1,
                    "improvement": improvement,
                    "judge": judge
                    or {
                        "prefer_repaired": True,
                        "original_answer_support": 0.2,
                        "repaired_answer_support": 0.9,
                        "regression_risk": 0.1,
                        "confidence": 0.9,
                        "reason": "fixture",
                    },
                    "judge_error": None,
                }
            ],
        },
    }


ACCEPTANCE = {
    "support_tolerance": 0.05,
    "max_regression_risk": 0.35,
    "improvement_threshold": 0.02,
}


class EfficiencyPolicyAnalysisTests(unittest.TestCase):
    def test_risk_margin_accepts_only_large_improvements(self):
        rows = [
            source("large", "1", "2", 0.5),
            source("small", "1", "2", 0.2),
        ]
        applied = apply_risk_margin_rows(rows, 0.4)
        self.assertTrue(applied[0]["accepted"])
        self.assertTrue(applied[0]["final_correct"])
        self.assertFalse(applied[1]["accepted"])
        self.assertFalse(applied[1]["final_correct"])

    def test_answer_change_only_skips_same_answer_judgment(self):
        rows = [
            source("same", "2", "2.0", 0.5),
            source("changed", "1", "2", 0.5),
        ]
        result = analyze_answer_change_only_judging(rows, acceptance=ACCEPTANCE)
        self.assertEqual(result["eligible_judge_calls"], 2)
        self.assertEqual(result["skipped_same_answer_calls"], 1)
        self.assertEqual(result["required_answer_change_calls"], 1)
        self.assertFalse(result["rows"][0]["accepted"])
        self.assertTrue(result["rows"][0]["final_correct"])
        self.assertTrue(result["rows"][1]["accepted"])
        self.assertTrue(result["rows"][1]["final_correct"])

    def test_usage_estimate_retains_only_required_share(self):
        rows = [
            source("same", "2", "2.0", 0.5),
            source("changed", "1", "2", 0.5),
        ]
        result = analyze_answer_change_only_judging(rows, acceptance=ACCEPTANCE)
        estimate = estimate_retained_judge_usage(
            operation={"input_tokens": 1000, "output_tokens": 200},
            eligible=result["eligible"],
            required=result["required"],
        )
        self.assertEqual(estimate["logical_calls"], 1)
        self.assertGreater(estimate["total_tokens"], 0)
        self.assertLess(estimate["total_tokens"], 1200)


if __name__ == "__main__":
    unittest.main()
