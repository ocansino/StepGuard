import json
import hashlib
import tempfile
import unittest
from pathlib import Path

from scripts.prepare_processbench_math_openai_self_intervention import (
    GOLD_FIELDS,
    finalize_scores,
    join_gold_answers,
    prepare_openai_base,
)
from src.io_utils import read_jsonl, write_jsonl
from src.config import load_config


ROOT = Path(__file__).resolve().parents[1]
DETECTOR_COMPLETION_CONFIG = (
    ROOT
    / "configs"
    / "processbench_math_numeric_openai_self_intervention_185_detector_completion_v1.yaml"
)
FULL_REGENERATION_CONFIG = (
    ROOT
    / "configs"
    / "processbench_math_numeric_openai_self_intervention_400_full_regeneration_one_shot_v1.yaml"
)


def score(steps, earliest=None):
    return {
        "steps": steps,
        "scores": {"verifier": [0.0] * len(steps), "contradiction": [0.0] * len(steps)},
        "risks": [0.0] * len(steps),
        "earliest_bad_step": earliest,
        "risk_summary": {"avg_risk": 0.0, "max_risk": 0.0, "num_risky_steps": 0},
    }


class OpenAISelfInterventionPreparationTests(unittest.TestCase):
    def test_full_regeneration_config_pins_complete_scored_base(self):
        config = load_config(FULL_REGENERATION_CONFIG).raw
        experiment = config["experiment"]
        input_path = ROOT / config["dataset_path"]
        rows = list(read_jsonl(input_path))
        self.assertEqual(len(rows), 400)
        self.assertEqual(hashlib.sha256(input_path.read_bytes()).hexdigest(), experiment["scored_inputs_sha256"])
        self.assertEqual(experiment["expected_triggers"], 66)
        self.assertEqual(
            sum(
                row["candidate_pool"]["original_score"].get("earliest_bad_step")
                is not None
                for row in rows
            ),
            66,
        )
        self.assertTrue(experiment["same_model_for_base_and_intervention"])
        self.assertFalse(experiment["process_labels_applicable"])
        self.assertTrue(experiment["candidate_gold_blinded"])
        self.assertTrue(experiment["reuse_original_scores"])
        self.assertEqual(config["candidate_generation"]["mode"], "full_regeneration")
        self.assertEqual(config["scoring"]["max_iters"], 1)
        self.assertTrue(all(not (GOLD_FIELDS & set(row)) for row in rows))

    def test_detector_completion_config_pins_gold_blind_inputs(self):
        config = load_config(DETECTOR_COMPLETION_CONFIG).raw
        input_path = ROOT / config["dataset_path"]
        rows = list(read_jsonl(input_path))
        digest = hashlib.sha256(input_path.read_bytes()).hexdigest()
        self.assertEqual(len(rows), 185)
        self.assertEqual(digest, config["processbench"]["challenge_inputs_sha256"])
        self.assertTrue(config["processbench"]["blinded"])
        self.assertFalse(config["processbench"]["process_labels_applicable"])
        self.assertEqual(config["scoring"]["risk_threshold"], 0.05)
        self.assertEqual(config["scoring"]["risk_formula"], "verifier_only")
        self.assertEqual(config["model"]["name"], "gpt-5.4-mini-2026-03-17")
        self.assertEqual(config["execution"]["max_concurrency"], 1)
        self.assertTrue(all(not (GOLD_FIELDS & set(row)) for row in rows))

    def test_prepare_finalize_and_join_gold(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root = Path(directory)
            source_path = root / "pool.jsonl"
            completion_path = root / "completion.jsonl"
            prepared_dir = root / "prepared"
            source = [
                {
                    "id": "a",
                    "task": "math",
                    "question": "q1",
                    "model_trace": "Step 1: old",
                    "model_answer": "0",
                    "benchmark": {"source_id": "a"},
                    "math_reference": {"answer_contract": "plain_numeric_v1"},
                    "candidate_pool": {
                        "proposals": [
                            {
                                "candidate_trace": "Step 1: new",
                                "candidate_answer": "1",
                                "candidate_score": score(["Step 1: new"]),
                            }
                        ]
                    },
                },
                {
                    "id": "b",
                    "task": "math",
                    "question": "q2",
                    "model_trace": "Step 1: old",
                    "model_answer": "0",
                    "benchmark": {"source_id": "b"},
                    "math_reference": {"answer_contract": "plain_numeric_v1"},
                    "candidate_pool": {"proposals": []},
                },
            ]
            completion = [
                {
                    "id": "b",
                    "model_trace": "Step 1: completed",
                    "model_answer": "2",
                    "model": "gpt-5.4-mini-2026-03-17",
                    "prompt_id": "cot_steps_v1",
                }
            ]
            write_jsonl(source_path, source)
            write_jsonl(completion_path, completion)
            manifest = prepare_openai_base(
                candidate_pool_path=source_path,
                completion_path=completion_path,
                output_dir=prepared_dir,
                expected_records=2,
                expected_reused_scores=1,
                expected_completion=1,
            )
            self.assertEqual(manifest["records"], 2)
            base = list(read_jsonl(prepared_dir / "openai_base_400_inputs.jsonl"))
            self.assertEqual([row["model_answer"] for row in base], ["1", "2"])
            self.assertTrue(all("gold_answer" not in row for row in base))

            prediction_path = root / "predictions.jsonl"
            write_jsonl(
                prediction_path,
                [
                    {
                        "id": "b",
                        "stepguard_score": score(["Step 1: completed"]),
                    }
                ],
            )
            scored_path = root / "scored.jsonl"
            count = finalize_scores(
                base_path=prepared_dir / "openai_base_400_inputs.jsonl",
                reused_scored_path=prepared_dir / "openai_base_215_reused_scored.jsonl",
                predictions_path=prediction_path,
                output_path=scored_path,
                expected_records=2,
            )
            self.assertEqual(count, 2)
            self.assertTrue(
                all(row["candidate_pool"]["original_score"] for row in read_jsonl(scored_path))
            )

            gold_path = root / "gold.jsonl"
            write_jsonl(gold_path, [{"id": "a", "gold_answer": "1"}, {"id": "b", "gold_answer": "3"}])
            joined_path = root / "joined.jsonl"
            join_gold_answers(
                candidate_pool_path=scored_path,
                gold_path=gold_path,
                output_path=joined_path,
            )
            joined = list(read_jsonl(joined_path))
            self.assertEqual([row["base_answer_correct"] for row in joined], [True, False])
            self.assertTrue(all("gold_label" not in row for row in joined))


if __name__ == "__main__":
    unittest.main()
