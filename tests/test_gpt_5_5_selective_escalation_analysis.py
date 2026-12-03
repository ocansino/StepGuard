from __future__ import annotations

import math
import unittest
from pathlib import Path

import yaml

from scripts.analyze_gpt_5_5_selective_escalation import (
    build_report,
    estimate_cost,
    random_routing_control,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = (
    ROOT
    / "configs"
    / "processbench_math_numeric_gpt_5_5_selective_escalation_analysis_v1.yaml"
)


class Gpt55SelectiveEscalationAnalysisTests(unittest.TestCase):
    def test_cost_estimate_uses_input_and_output_prices(self) -> None:
        cost = estimate_cost(
            {"input_tokens": 1_000_000, "output_tokens": 2_000_000},
            {"input_usd_per_million": 5.0, "output_usd_per_million": 30.0},
        )
        self.assertEqual(cost["input_usd"], 5.0)
        self.assertEqual(cost["output_usd"], 60.0)
        self.assertEqual(cost["total_usd"], 65.0)

    def test_random_control_matches_simple_all_correction_population(self) -> None:
        records = [
            {"original_correct": False, "regenerated_correct": True},
            {"original_correct": False, "regenerated_correct": True},
            {"original_correct": True, "regenerated_correct": True},
            {"original_correct": True, "regenerated_correct": True},
        ]
        control = random_routing_control(records, budget=2, confidence_level=0.95)
        self.assertEqual(control["population"]["available_corrections"], 2)
        self.assertEqual(control["population"]["available_regressions"], 0)
        self.assertTrue(math.isclose(control["expected"]["net_gain"], 1.0))
        self.assertTrue(math.isclose(control["expected"]["final_accuracy"], 0.75))

    def test_frozen_report_reproduces_primary_results(self) -> None:
        config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        report = build_report(config)
        methods = report["methods"]

        self.assertEqual(methods["original"]["final_correct"], 224)
        self.assertEqual(methods["gpt_5_4_mini_unconditional"]["final_correct"], 354)
        self.assertEqual(methods["gpt_5_5_selective"]["final_correct"], 371)
        self.assertEqual(methods["gpt_5_5_unconditional"]["final_correct"], 396)
        self.assertEqual(methods["gpt_5_5_selective"]["correct_to_wrong"], 0)
        self.assertEqual(report["routing_efficiency"]["calls_avoided"], 185)
        self.assertEqual(report["output_budget_audit"]["output_token_limit_hits"], 3)


if __name__ == "__main__":
    unittest.main()

