import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.prepare_processbench_math_challenge import (
    attach_frozen_detector_scores,
    build_eligible_records,
    extract_boxed_expressions,
    extract_original_answer,
    freeze_challenge,
    join_gold,
    load_math_references,
    write_untriggered_generation_inputs,
)
from src.io_utils import read_jsonl, write_jsonl


def _pb_record(index: int, *, trace_answer: str, correct: bool) -> dict:
    return {
        "id": f"processbench:math:math-{index}",
        "task": "math",
        "question": f"Problem {index}?",
        "model_trace": f"Step 1: Work.\n\nStep 2: \\boxed{{{trace_answer}}}",
        "benchmark_steps": ["Work.", f"\\boxed{{{trace_answer}}}"],
        "generator": "test-generator",
        "gold_label": -1 if correct else 0,
        "gold_earliest_bad_step": None if correct else 0,
        "final_answer_correct": correct,
        "benchmark": {"split": "math", "source_id": f"math-{index}"},
    }


class ProcessBenchMathChallengeTests(unittest.TestCase):
    def test_boxed_extraction_supports_nested_braces(self):
        self.assertEqual(
            extract_boxed_expressions(r"before \boxed{\frac{1}{2}} after"),
            [r"\frac{1}{2}"],
        )
        self.assertEqual(
            extract_original_answer("Step 1: x\nFinal Answer: The final answer is 12."),
            "The final answer is 12.",
        )

    def test_build_eligible_records_requires_numeric_compatible_scoring(self):
        records = [
            _pb_record(0, trace_answer="4", correct=True),
            _pb_record(1, trace_answer="5", correct=False),
            _pb_record(2, trace_answer="x+4", correct=False),
        ]
        references = {
            "Problem 0?": {
                "gold_answer": "4",
                "subject": "algebra",
                "source_index": 0,
                "level": "Level 1",
                "type": "Algebra",
            },
            "Problem 1?": {
                "gold_answer": "4",
                "subject": "algebra",
                "source_index": 1,
                "level": "Level 2",
                "type": "Algebra",
            },
            "Problem 2?": {
                "gold_answer": "4",
                "subject": "algebra",
                "source_index": 2,
                "level": "Level 3",
                "type": "Algebra",
            },
        }

        eligible, excluded = build_eligible_records(records, references)

        self.assertEqual(len(eligible), 2)
        self.assertEqual(
            excluded,
            {"normalizer_disagrees_with_processbench": 1},
        )
        inputs = [pair[0] for pair in eligible]
        self.assertNotIn("gold_answer", inputs[0])
        self.assertNotIn("gold_label", inputs[0])
        self.assertEqual(inputs[0]["model_answer"], "4")

    def test_freeze_is_deterministic_and_keeps_gold_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            processbench_path = root / "processbench.jsonl"
            parquet_root = root / "math"
            subject_dir = parquet_root / "algebra"
            subject_dir.mkdir(parents=True)
            output_one = root / "out-one"
            output_two = root / "out-two"

            records = [
                _pb_record(index, trace_answer=str(index), correct=True)
                for index in range(4)
            ]
            write_jsonl(processbench_path, records)
            table = pa.Table.from_pylist(
                [
                    {
                        "problem": f"Problem {index}?",
                        "solution": f"Answer \\boxed{{{index}}}",
                        "level": "Level 1",
                        "type": "Algebra",
                    }
                    for index in range(4)
                ]
            )
            pq.write_table(table, subject_dir / "test-00000-of-00001.parquet")

            first = freeze_challenge(
                processbench_path=processbench_path,
                math_parquet_root=parquet_root,
                output_dir=output_one,
                seed=17,
                records=3,
            )
            second = freeze_challenge(
                processbench_path=processbench_path,
                math_parquet_root=parquet_root,
                output_dir=output_two,
                seed=17,
                records=3,
            )

            self.assertEqual(first["record_ids"], second["record_ids"])
            inputs = list(read_jsonl(Path(first["inputs_path"])))
            gold = list(read_jsonl(Path(first["gold_path"])))
            self.assertEqual(len(inputs), 3)
            self.assertEqual(len(gold), 3)
            self.assertNotIn("gold_answer", inputs[0])
            self.assertIn("gold_answer", gold[0])
            self.assertEqual(first["eligible_records"], 4)

    def test_freeze_can_select_a_nonoverlapping_confirmatory_rank_interval(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            processbench_path = root / "processbench.jsonl"
            parquet_root = root / "math"
            subject_dir = parquet_root / "algebra"
            subject_dir.mkdir(parents=True)

            records = [
                _pb_record(index, trace_answer=str(index), correct=True)
                for index in range(6)
            ]
            write_jsonl(processbench_path, records)
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "problem": f"Problem {index}?",
                            "solution": f"Answer \\boxed{{{index}}}",
                            "level": "Level 1",
                            "type": "Algebra",
                        }
                        for index in range(6)
                    ]
                ),
                subject_dir / "test-00000-of-00001.parquet",
            )

            pilot = freeze_challenge(
                processbench_path=processbench_path,
                math_parquet_root=parquet_root,
                output_dir=root / "pilot",
                seed=17,
                records=2,
                artifact_prefix="pilot_2",
            )
            confirmatory = freeze_challenge(
                processbench_path=processbench_path,
                math_parquet_root=parquet_root,
                output_dir=root / "confirmatory",
                seed=17,
                records=3,
                selection_offset=2,
                artifact_prefix="confirmatory_3",
                cohort_role="confirmatory",
            )

            self.assertFalse(set(pilot["record_ids"]) & set(confirmatory["record_ids"]))
            self.assertEqual(confirmatory["selection_rank_start"], 3)
            self.assertEqual(confirmatory["selection_rank_end"], 5)
            self.assertEqual(confirmatory["cohort_role"], "confirmatory")
            self.assertEqual(confirmatory["eligible_records_remaining_after_cohort"], 1)
            self.assertEqual(
                pilot["eligible_ranking_sha256"],
                confirmatory["eligible_ranking_sha256"],
            )

    def test_join_gold_requires_identical_ids_and_validates_original(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate_path = root / "candidate.jsonl"
            gold_path = root / "gold.jsonl"
            output_path = root / "unblinded.jsonl"
            write_jsonl(
                candidate_path,
                [
                    {
                        "id": "r1",
                        "task": "math",
                        "model_answer": "4",
                        "candidate_pool": {"proposals": []},
                    }
                ],
            )
            write_jsonl(
                gold_path,
                [
                    {
                        "id": "r1",
                        "gold_answer": "4",
                        "gold_label": -1,
                        "gold_earliest_bad_step": None,
                        "final_answer_correct": True,
                    }
                ],
            )

            self.assertEqual(
                join_gold(
                    candidate_pool_path=candidate_path,
                    gold_path=gold_path,
                    output_path=output_path,
                ),
                1,
            )
            merged = list(read_jsonl(output_path))[0]
            self.assertEqual(merged["gold_answer"], "4")
            self.assertTrue(merged["final_answer_correct"])

    def test_attach_scores_preserves_blinding_and_freezes_original_score(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs_path = root / "inputs.jsonl"
            predictions_path = root / "predictions.jsonl"
            output_path = root / "scored.jsonl"
            steps = ["Step 1: Work."]
            write_jsonl(
                inputs_path,
                [
                    {
                        "id": "r1",
                        "task": "math",
                        "question": "Problem?",
                        "model_trace": "Step 1: Work.",
                        "model_answer": "4",
                        "benchmark_steps": steps,
                    }
                ],
            )
            score = {
                "steps": steps,
                "scores": {"verifier": [0.1], "contradiction": [0.0]},
                "risks": [0.1],
                "earliest_bad_step": 0,
                "risk_summary": {
                    "avg_risk": 0.1,
                    "max_risk": 0.1,
                    "num_risky_steps": 1,
                },
            }
            write_jsonl(
                predictions_path,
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

            self.assertEqual(
                attach_frozen_detector_scores(
                    inputs_path=inputs_path,
                    predictions_path=predictions_path,
                    output_path=output_path,
                ),
                1,
            )
            row = list(read_jsonl(output_path))[0]
            self.assertNotIn("gold_answer", row)
            self.assertEqual(row["candidate_pool"]["original_score"], score)
            self.assertEqual(
                row["candidate_pool"]["original_score_source"],
                "processbench_strict_blind_prediction",
            )

    def test_untriggered_selection_is_blind_and_uses_frozen_detector_decisions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scored_path = root / "scored.jsonl"
            output_path = root / "untriggered.jsonl"
            rows = []
            for index, earliest in enumerate((None, 0, None)):
                rows.append(
                    {
                        "id": f"r{index}",
                        "task": "math",
                        "question": f"Question {index}",
                        "model_trace": "Step 1: Work.",
                        "model_answer": str(index),
                        "candidate_pool": {
                            "original_score": {"earliest_bad_step": earliest},
                            "proposals": [],
                        },
                    }
                )
            write_jsonl(scored_path, rows)

            self.assertEqual(
                write_untriggered_generation_inputs(
                    scored_inputs_path=scored_path,
                    output_path=output_path,
                    expected_records=2,
                ),
                2,
            )
            selected = list(read_jsonl(output_path))
            self.assertEqual([row["id"] for row in selected], ["r0", "r2"])
            self.assertTrue(all("gold_answer" not in row for row in selected))


if __name__ == "__main__":
    unittest.main()
