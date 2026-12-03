from __future__ import annotations

import math
import unittest
from pathlib import Path

import yaml

from scripts.analyze_gpt_5_5_cost_accuracy_frontier import (
    build_report,
    cost_for_budget,
    ranked_selection,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = (
    ROOT
    / "configs"
    / "processbench_math_numeric_gpt_5_5_cost_accuracy_frontier_v1.yaml"
)
CONFIG_V2_PATH = (
    ROOT
    / "configs"
    / "processbench_math_numeric_gpt_5_5_cost_accuracy_frontier_v2.yaml"
)


class Gpt55CostAccuracyFrontierTests(unittest.TestCase):
    def test_ranked_selection_uses_risk_then_nli_then_id(self) -> None:
        records = [
            {"id": "b", "max_risk": 0.0, "max_nli_contradiction": 0.8},
            {"id": "a", "max_risk": 0.9, "max_nli_contradiction": 0.1},
            {"id": "c", "max_risk": 0.0, "max_nli_contradiction": 0.9},
        ]
        self.assertEqual(ranked_selection(records, 2), [False, True, True])

    def test_cost_includes_fixed_detector_and_scaled_generation(self) -> None:
        result = cost_for_budget(
            budget=50,
            records=100,
            detector_cost={"total_usd": 1.0},
            full_generation_cost={"total_usd": 10.0},
        )
        self.assertEqual(result["generation_usd_estimate"], 5.0)
        self.assertEqual(result["end_to_end_usd_estimate"], 6.0)
        self.assertTrue(math.isclose(result["savings_fraction_estimate"], 0.4))

    def test_frozen_artifacts_reproduce_audited_frontier(self) -> None:
        config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        report = build_report(config)
        modes = report["modes"]

        self.assertEqual(report["original"]["final_correct"], 224)
        self.assertEqual(
            report["unconditional_gpt_5_5"]["observed"]["final_correct"], 397
        )
        self.assertEqual(modes["budget_mode"]["observed"]["generation_calls"], 215)
        self.assertEqual(modes["budget_mode"]["observed"]["final_correct"], 372)
        self.assertEqual(modes["balanced_mode"]["observed"]["generation_calls"], 260)
        self.assertEqual(modes["balanced_mode"]["observed"]["final_correct"], 378)
        self.assertEqual(modes["performance_mode"]["observed"]["generation_calls"], 335)
        self.assertEqual(modes["performance_mode"]["observed"]["final_correct"], 390)
        self.assertEqual(
            modes["performance_mode"]["optimistic_output_cap_sensitivity"]["final_correct"],
            393,
        )
        self.assertGreater(
            modes["performance_mode"]["cost"]["savings_fraction_estimate"], 0.05
        )

    def test_measured_retries_recover_all_three_capped_answers(self) -> None:
        config = yaml.safe_load(CONFIG_V2_PATH.read_text(encoding="utf-8"))
        report = build_report(config)
        measured = report["measured_retry_modes"]

        self.assertTrue(report["output_budget_sensitivity"]["all_retries_correct"])
        self.assertEqual(
            report["unconditional_gpt_5_5"]["measured_output_cap_retry"]["final_correct"],
            400,
        )
        self.assertEqual(measured["budget_mode"]["observed"]["final_correct"], 375)
        self.assertEqual(measured["balanced_mode"]["observed"]["final_correct"], 381)
        self.assertEqual(measured["performance_mode"]["observed"]["final_correct"], 393)
        self.assertGreater(
            measured["performance_mode"]["two_pass_savings_fraction_estimate"],
            0.045,
        )


if __name__ == "__main__":
    unittest.main()

