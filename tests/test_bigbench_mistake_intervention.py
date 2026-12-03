import tempfile
import unittest
from pathlib import Path

from scripts.prepare_bigbench_mistake_intervention import (
    join_gold,
    prepare_intervention_inputs,
)
from src.io_utils import read_jsonl, write_jsonl


class BigBenchMistakeInterventionTests(unittest.TestCase):
    def test_prepare_keeps_gold_separate_and_freezes_trigger(self):
        with tempfile.TemporaryDirectory(dir=Path("tests")) as directory:
            root = Path(directory)
            inputs = root / "inputs.jsonl"
            predictions = root / "predictions.jsonl"
            labels = root / "labels.jsonl"
            output = root / "prepared"
            record = {
                "id": "r1",
                "task": "bigbench_mistake",
                "question": "Which option is correct?",
                "model_trace": "Step 1: Work.\nFinal answer: (A)",
                "model_answer": "(A)",
                "benchmark_steps": ["Work."],
            }
            score = {
                "steps": ["Work."],
                "scores": {"verifier": [0.9], "contradiction": [0.0]},
                "risks": [0.9],
                "earliest_bad_step": 0,
                "risk_summary": {
                    "avg_risk": 0.9,
                    "max_risk": 0.9,
                    "num_risky_steps": 1,
                },
            }
            write_jsonl(inputs, [record])
            write_jsonl(
                predictions,
                [
                    {
                        "id": "r1",
                        "detector_identity": {
                            "risk_threshold": 0.05,
                            "scoring": {"risk_formula": "verifier_only"},
                        },
                        "stepguard_score": score,
                    }
                ],
            )
            write_jsonl(
                labels,
                [
                    {
                        "id": "r1",
                        "gold_answer": "(B)",
                        "gold_label": 0,
                        "gold_earliest_bad_step": 0,
                        "final_answer_correct": False,
                    }
                ],
            )

            manifest = prepare_intervention_inputs(
                inputs_path=inputs,
                predictions_path=predictions,
                labels_path=labels,
                output_dir=output,
                expected_records=1,
                expected_triggers=1,
            )
            scored = list(
                read_jsonl(output / "heldout_300_task_guided_scored_inputs.jsonl")
            )[0]
            self.assertNotIn("gold_answer", scored)
            self.assertEqual(scored["candidate_pool"]["original_score"], score)
            self.assertEqual(manifest["frozen_triggers"], 1)

    def test_join_gold_validates_original_answer(self):
        with tempfile.TemporaryDirectory(dir=Path("tests")) as directory:
            root = Path(directory)
            candidate = root / "candidate.jsonl"
            labels = root / "labels.jsonl"
            output = root / "unblinded.jsonl"
            write_jsonl(
                candidate,
                [
                    {
                        "id": "r1",
                        "task": "bigbench_mistake",
                        "model_answer": "(A)",
                        "candidate_pool": {"proposals": []},
                    }
                ],
            )
            write_jsonl(
                labels,
                [
                    {
                        "id": "r1",
                        "gold_answer": "(B)",
                        "gold_label": 0,
                        "gold_earliest_bad_step": 0,
                        "final_answer_correct": False,
                    }
                ],
            )
            self.assertEqual(
                join_gold(
                    candidate_pool_path=candidate,
                    labels_path=labels,
                    output_path=output,
                ),
                1,
            )
            self.assertEqual(list(read_jsonl(output))[0]["gold_answer"], "(B)")


if __name__ == "__main__":
    unittest.main()

