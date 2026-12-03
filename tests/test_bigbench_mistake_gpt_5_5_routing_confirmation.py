from __future__ import annotations

import unittest
from pathlib import Path

import yaml

from scripts.analyze_bigbench_mistake_gpt_5_5_routing_confirmation import (
    audited_answer_correct,
    build_report,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = (
    ROOT
    / "configs"
    / "bigbench_mistake_nonmath_gpt_5_5_routing_confirmation_completed200_analysis_v1.yaml"
)


class BigBenchMistakeGpt55RoutingConfirmationTests(unittest.TestCase):
    def test_audited_answer_accepts_leading_choice_with_text(self) -> None:
        self.assertTrue(audited_answer_correct("(A) Ulysses.", "(A)"))
        self.assertTrue(audited_answer_correct("D) The falcon", "(D)"))
        self.assertFalse(audited_answer_correct("(B) Other", "(A)"))

    def test_audited_answer_preserves_exact_text_behavior(self) -> None:
        self.assertTrue(audited_answer_correct("alpha beta", "alpha beta"))
        self.assertFalse(audited_answer_correct("alpha", "alpha beta"))

    def test_frozen_completed_scope_reproduces_results(self) -> None:
        config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        report = build_report(config)

        self.assertEqual(report["original"]["final_correct"], 30)
        self.assertEqual(
            report["unconditional_gpt_5_5"]["summary"]["final_correct"],
            200,
        )
        self.assertEqual(report["modes"]["budget"]["summary"]["final_correct"], 143)
        self.assertEqual(report["modes"]["budget"]["summary"]["generation_calls"], 130)
        self.assertEqual(report["modes"]["performance"]["summary"]["final_correct"], 175)
        self.assertEqual(report["modes"]["performance"]["summary"]["generation_calls"], 168)
        self.assertGreater(
            report["modes"]["performance"]["cost"]["savings_fraction_estimate"],
            0.05,
        )


if __name__ == "__main__":
    unittest.main()

