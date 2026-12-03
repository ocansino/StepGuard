import json
import tempfile
import unittest
from pathlib import Path

from scripts.bigbench_mistake import (
    GOLD_FIELDS,
    SOURCE_TASKS,
    convert_record,
    freeze_protocol,
    normalize_answer,
    prepare_task,
    select_partitions,
)
from src.io_utils import read_jsonl
from src.task_profiles import get_task_profile


def source_record(*, mistake_index, answer="(A)", target="(A)"):
    return {
        "input": "Which option follows from the statements?\n(A) First\n(B) Second",
        "steps": [
            "Review the statements.",
            "So the answer is (A)",
        ],
        "answer": answer,
        "target": target,
        "mistake_index": mistake_index,
    }


def prepared_record(task, index, *, error):
    return convert_record(
        source_record(mistake_index=0 if error else None),
        task,
        index,
    )


class BigBenchMistakeAdapterTests(unittest.TestCase):
    def test_answer_normalization_handles_choices_and_exact_text(self):
        self.assertEqual(normalize_answer("The answer is (A)."), "A")
        self.assertEqual(normalize_answer("(a)"), "A")
        self.assertEqual(
            normalize_answer("  pear   plum apple "),
            "pear plum apple",
        )

    def test_task_profile_uses_nonmath_prompts_and_exact_answer_matching(self):
        profile = get_task_profile("bigbench_mistake")
        self.assertTrue(profile.answers_match("Final answer: (A)", "(a)"))
        self.assertTrue(
            profile.answers_match(
                "Final answer: pear plum apple",
                "pear   plum apple",
            )
        )
        verifier_prompt = profile.build_verifier_prompt(
            "Arrange the objects.",
            ["First step", "Second step"],
        )
        self.assertIn("self-contained logical or symbolic", verifier_prompt)
        self.assertNotIn("math reasoning", verifier_prompt)
        repair_prompt = profile.build_repair_prompt(
            "Arrange the objects.",
            ["Step 1: First step"],
            2,
        )
        self.assertIn("Final answer: <answer>", repair_prompt)

    def test_convert_record_preserves_zero_based_mistake_location(self):
        converted = convert_record(
            source_record(mistake_index=0, answer="(B)", target="(A)"),
            "logical_deduction",
            7,
        )
        self.assertEqual(
            converted["id"],
            "bigbench_mistake:logical_deduction:0007",
        )
        self.assertEqual(converted["task"], "bigbench_mistake")
        self.assertEqual(converted["gold_label"], 0)
        self.assertEqual(converted["gold_earliest_bad_step"], 0)
        self.assertFalse(converted["final_answer_correct"])
        self.assertEqual(len(converted["benchmark_steps"]), 2)
        self.assertEqual(len(converted["benchmark_steps"]), len(converted["model_trace"].split("\n\n")))

    def test_null_mistake_becomes_no_error_label(self):
        converted = convert_record(
            source_record(mistake_index=None),
            "word_sorting",
            2,
        )
        self.assertEqual(converted["gold_label"], -1)
        self.assertIsNone(converted["gold_earliest_bad_step"])
        self.assertTrue(converted["final_answer_correct"])

    def test_empty_extracted_answer_is_preserved_as_incorrect(self):
        converted = convert_record(
            source_record(mistake_index=0, answer=None, target="(A)"),
            "logical_deduction",
            15,
        )
        self.assertEqual(converted["model_answer"], "")
        self.assertFalse(converted["final_answer_correct"])
        self.assertTrue(converted["metadata"]["source_answer_missing"])

    def test_prepare_task_is_offline_and_hashes_source_and_output(self):
        with tempfile.TemporaryDirectory(dir=Path("tests")) as temp_dir:
            temp_path = Path(temp_dir)
            source_path = temp_path / "source.jsonl"
            output_path = temp_path / "prepared.jsonl"
            rows = [
                source_record(mistake_index=0, answer="(B)"),
                source_record(mistake_index=None),
            ]
            source_path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            summary = prepare_task(
                source_path=source_path,
                output_path=output_path,
                task="tracking_shuffled_objects",
                enforce_official_count=False,
            )
            self.assertEqual(summary["records"], 2)
            self.assertEqual(summary["error_traces"], 1)
            self.assertEqual(summary["no_error_traces"], 1)
            self.assertEqual(len(summary["source_sha256"]), 64)
            self.assertEqual(len(summary["output_sha256"]), 64)
            self.assertEqual(len(list(read_jsonl(output_path))), 2)

    def test_partition_selection_is_deterministic_disjoint_and_stratified(self):
        records_by_task = {}
        for task in SOURCE_TASKS:
            records_by_task[task] = [
                *(prepared_record(task, index, error=True) for index in range(6)),
                *(prepared_record(task, 100 + index, error=False) for index in range(4)),
            ]
        quotas = {
            "development_100": {
                task: {"error": 2, "no_error": 1}
                for task in SOURCE_TASKS
            },
            "heldout_300": {
                task: {"error": 2, "no_error": 2}
                for task in SOURCE_TASKS
            },
        }
        first = select_partitions(records_by_task, seed=17, quotas=quotas)
        second = select_partitions(records_by_task, seed=17, quotas=quotas)
        self.assertEqual(first, second)
        development_ids = {row["id"] for row in first["development_100"]}
        heldout_ids = {row["id"] for row in first["heldout_300"]}
        self.assertFalse(development_ids.intersection(heldout_ids))
        self.assertEqual(len(development_ids), 9)
        self.assertEqual(len(heldout_ids), 12)

    def test_frozen_heldout_inputs_remove_every_gold_field(self):
        with tempfile.TemporaryDirectory(dir=Path("tests")) as temp_dir:
            temp_path = Path(temp_dir)
            prepared_dir = temp_path / "prepared"
            output_dir = temp_path / "protocol"
            prepared_dir.mkdir()
            quotas = {
                "development_100": {
                    task: {"error": 1, "no_error": 1}
                    for task in SOURCE_TASKS
                },
                "heldout_300": {
                    task: {"error": 1, "no_error": 1}
                    for task in SOURCE_TASKS
                },
            }
            for task in SOURCE_TASKS:
                rows = [
                    prepared_record(task, 0, error=True),
                    prepared_record(task, 1, error=True),
                    prepared_record(task, 100, error=False),
                    prepared_record(task, 101, error=False),
                ]
                path = prepared_dir / f"{task}.jsonl"
                path.write_text(
                    "\n".join(json.dumps(row) for row in rows) + "\n",
                    encoding="utf-8",
                )
            (prepared_dir / "source_manifest.json").write_text(
                json.dumps({"fixture": True}),
                encoding="utf-8",
            )
            manifest = freeze_protocol(
                prepared_dir=prepared_dir,
                output_dir=output_dir,
                seed=29,
                quotas=quotas,
            )
            inputs = list(read_jsonl(output_dir / "heldout_300_inputs.jsonl"))
            labels = list(read_jsonl(output_dir / "heldout_300_labels.jsonl"))
            self.assertEqual(len(inputs), 6)
            self.assertEqual(len(labels), 6)
            self.assertTrue(
                all(GOLD_FIELDS.isdisjoint(row) for row in inputs)
            )
            self.assertEqual(
                {row["id"] for row in inputs},
                {row["id"] for row in labels},
            )
            self.assertTrue(manifest["heldout_policy"]["configuration_must_be_frozen_before_unblinding"])


if __name__ == "__main__":
    unittest.main()
