import unittest

from scripts.analyze_processbench_math_openai_self_intervention import (
    answer_error_targeting,
    direct_policy_rows,
)


class OpenAISelfInterventionAnalysisTests(unittest.TestCase):
    def test_answer_error_targeting_uses_final_answers_only(self):
        rows = [
            {
                "task": "math",
                "model_answer": "1",
                "gold_answer": "1",
                "candidate_pool": {"proposals": [{}]},
            },
            {
                "task": "math",
                "model_answer": "0",
                "gold_answer": "2",
                "candidate_pool": {"proposals": [{}]},
            },
            {
                "task": "math",
                "model_answer": "3",
                "gold_answer": "3",
                "candidate_pool": {"proposals": []},
            },
            {
                "task": "math",
                "model_answer": "0",
                "gold_answer": "4",
                "candidate_pool": {"proposals": []},
            },
        ]
        metrics = answer_error_targeting(rows)
        self.assertEqual(metrics["true_positive"], 1)
        self.assertEqual(metrics["false_positive"], 1)
        self.assertEqual(metrics["false_negative"], 1)
        self.assertEqual(metrics["true_negative"], 1)
        self.assertEqual(metrics["precision"], 0.5)
        self.assertEqual(metrics["recall"], 0.5)

    def test_direct_policy_applies_minimum_risk_improvement(self):
        rows = [
            {
                "id": "a",
                "task": "math",
                "model_answer": "0",
                "gold_answer": "1",
                "candidate_pool": {
                    "proposals": [
                        {
                            "candidate_answer": "1",
                            "improvement": 0.3,
                        }
                    ]
                },
            },
            {
                "id": "b",
                "task": "math",
                "model_answer": "0",
                "gold_answer": "2",
                "candidate_pool": {
                    "proposals": [
                        {
                            "candidate_answer": "2",
                            "improvement": 0.5,
                        }
                    ]
                },
            },
        ]
        outcomes = direct_policy_rows(rows, minimum_risk_improvement=0.4)
        self.assertFalse(outcomes[0]["accepted"])
        self.assertFalse(outcomes[0]["final_correct"])
        self.assertTrue(outcomes[1]["accepted"])
        self.assertTrue(outcomes[1]["final_correct"])


if __name__ == "__main__":
    unittest.main()
