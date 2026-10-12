import json
import tempfile
import unittest
from pathlib import Path

from scripts.analyze_processbench_verifier_threshold import analyze_thresholds
from scripts.processbench_runner import PREDICTION_SCHEMA_VERSION


def prediction(record_id, gold_label, verifier_scores):
    steps = [f"step {index}" for index in range(len(verifier_scores))]
    return {
        "prediction_schema_version": PREDICTION_SCHEMA_VERSION,
        "id": record_id,
        "gold_label": gold_label,
        "detector_identity": {
            "risk_threshold": 0.2,
            "scoring": {"risk_formula": "verifier_only"},
            "context": {
                "provider": "fixture",
                "model": "fixture-model",
                "dataset_path": "fixture.jsonl",
            },
        },
        "stepguard_score": {
            "steps": steps,
            "scores": {
                "verifier": verifier_scores,
                "contradiction": [0.0] * len(steps),
                "evidence_support": None,
            },
            "raw_verifier_judgments": [
                {"step_index": index, "p_wrong": value}
                for index, value in enumerate(verifier_scores)
            ],
        },
    }


class ProcessBenchVerifierThresholdTests(unittest.TestCase):
    def test_selects_threshold_from_frozen_grid_deterministically(self):
        records = [
            prediction("error-1", 1, [0.05, 0.80]),
            prediction("error-2", 0, [0.70, 0.10]),
            prediction("correct-1", -1, [0.05, 0.10]),
            prediction("correct-2", -1, [0.15, 0.20]),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )
            kwargs = {
                "provider": "fixture",
                "model_name": "fixture-model",
                "dataset_path": "fixture.jsonl",
                "source_config": "fixture.yaml",
                "predictions_path": path,
                "expected_records": 4,
                "threshold_grid": (0.10, 0.20, 0.30, 0.60),
            }
            first = analyze_thresholds(records, **kwargs)
            second = analyze_thresholds(records, **kwargs)

        self.assertEqual(first, second)
        self.assertEqual(
            first["selected"]["configuration"]["risk_threshold"],
            0.20,
        )
        self.assertEqual(
            first["selected"]["localization"]["official_processbench"]["f1"],
            1.0,
        )

    def test_rejects_provider_identity_mismatch(self):
        records = [prediction("error", 0, [0.8])]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            path.write_text(json.dumps(records[0]) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "provider mismatch"):
                analyze_thresholds(
                    records,
                    provider="other",
                    model_name="fixture-model",
                    dataset_path="fixture.jsonl",
                    source_config="fixture.yaml",
                    predictions_path=path,
                    expected_records=1,
                    threshold_grid=(0.2,),
                )

    def test_rejects_missing_nested_identity_context(self):
        record = prediction("error", 0, [0.8])
        del record["detector_identity"]["context"]
        records = [record]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError,
                "missing detector identity context",
            ):
                analyze_thresholds(
                    records,
                    provider="fixture",
                    model_name="fixture-model",
                    dataset_path="fixture.jsonl",
                    source_config="fixture.yaml",
                    predictions_path=path,
                    expected_records=1,
                    threshold_grid=(0.2,),
                )


if __name__ == "__main__":
    unittest.main()
