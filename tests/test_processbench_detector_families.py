import copy
import unittest

from scripts.processbench_runner import PREDICTION_SCHEMA_VERSION
from scripts.report_processbench_detector_families import (
    FAMILY_CONFIGS,
    build_family_report,
    paired_family_bootstrap,
)


def prediction(record_id, verifier, contradiction, gold_label):
    steps = [f"Step {index}" for index in range(len(verifier))]
    return {
        "prediction_schema_version": PREDICTION_SCHEMA_VERSION,
        "id": record_id,
        "gold_label": gold_label,
        "stepguard_score": {
            "steps": steps,
            "scores": {
                "verifier": verifier,
                "contradiction": contradiction,
            },
            "raw_verifier_judgments": [
                {
                    "step_index": index,
                    "verdict": "invalid" if score > 0.5 else "valid",
                    "p_wrong": score,
                }
                for index, score in enumerate(verifier)
            ],
        },
    }


def records():
    return [
        prediction("error-verifier", [0.0, 0.9], [0.0, 0.0], 1),
        prediction("error-contradiction", [0.0, 0.0], [0.9, 0.0], 0),
        prediction("correct-low", [0.0, 0.0], [0.0, 0.0], -1),
        prediction("correct-summed", [0.11, 0.0], [0.11, 0.0], -1),
    ]


def plan():
    return {
        "schema_version": 1,
        "status": "frozen",
        "selection_source": "development_only",
        "detectors": {
            "primary_submitted": copy.deepcopy(FAMILY_CONFIGS["weighted_reference"]),
            "development_selected": {
                "scoring": {
                    "risk_formula": "weighted",
                    "verifier_weight": 1.0,
                    "contradiction_weight": 0.0,
                },
                "risk_threshold": 0.05,
            },
        },
        "heldout_partition": {
            "name": "fixture",
            "records": 4,
            "labels_sha256": "0" * 64,
        },
        "bootstrap": {
            "method": "stratified_nonparametric_percentile_bootstrap",
            "strata": "gold_error_vs_correct_trace",
            "paired_detector_comparison": True,
            "resamples": 25,
            "seed": 20260920,
            "confidence_level": 0.95,
        },
    }


class ProcessBenchDetectorFamilyTests(unittest.TestCase):
    def test_family_configs_hold_threshold_constant(self):
        self.assertEqual(
            list(FAMILY_CONFIGS),
            [
                "verifier_only",
                "contradiction_only",
                "additive",
                "weighted_reference",
            ],
        )
        self.assertEqual(
            {config["risk_threshold"] for config in FAMILY_CONFIGS.values()},
            {0.2},
        )

    def test_report_marks_ablation_as_post_heldout_and_nonselective(self):
        value = build_family_report(
            development_records=records(),
            heldout_records=records(),
            plan=plan(),
            bootstrap_resamples=20,
        )

        self.assertFalse(value["selection_performed"])
        self.assertEqual(
            value["study_role"],
            "post_heldout_diagnostic_component_ablation",
        )
        self.assertFalse(
            value["configuration_policy"][
                "heldout_results_used_for_configuration_selection"
            ]
        )
        self.assertEqual(
            list(value["heldout"]["detectors"]),
            list(FAMILY_CONFIGS),
        )
        self.assertEqual(value["bootstrap"]["resamples"], 20)

    def test_additive_formula_is_evaluated_separately(self):
        value = build_family_report(
            development_records=records(),
            heldout_records=records(),
            plan=plan(),
            bootstrap_resamples=20,
        )
        additive = value["heldout"]["detectors"]["additive"]
        weighted = value["heldout"]["detectors"]["weighted_reference"]

        self.assertNotEqual(
            additive["localization"],
            weighted["localization"],
        )
        self.assertIn(
            "official_processbench_f1",
            value["heldout"]["paired_comparisons_to_weighted_reference"]
            ["additive"]["confidence_intervals"],
        )

    def test_family_bootstrap_is_deterministic(self):
        first = paired_family_bootstrap(
            records(),
            resamples=30,
            seed=7,
            confidence_level=0.95,
        )
        second = paired_family_bootstrap(
            records(),
            resamples=30,
            seed=7,
            confidence_level=0.95,
        )
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
