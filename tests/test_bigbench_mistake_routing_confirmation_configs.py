from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
PREPARED = ROOT / "data" / "prepared" / "bigbench_mistake" / "routing_confirmation_v1"
MANIFEST = PREPARED / "routing_confirmation_300_manifest.json"
INPUTS = PREPARED / "routing_confirmation_300_inputs.jsonl"
LABELS = PREPARED / "routing_confirmation_300_labels.jsonl"
DETECTOR_CONFIG = ROOT / "configs" / "bigbench_mistake_nonmath_openai_gpt_5_4_mini_routing_confirmation300_v1.yaml"
GENERATION_CONFIG = ROOT / "configs" / "bigbench_mistake_nonmath_openai_gpt_5_5_routing_confirmation300_regeneration_v1.yaml"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class BigBenchMistakeRoutingConfirmationConfigTests(unittest.TestCase):
    def test_prepared_split_is_blinded_balanced_and_frozen(self) -> None:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        inputs = [json.loads(line) for line in INPUTS.read_text(encoding="utf-8").splitlines()]
        gold_fields = {
            "gold_answer",
            "gold_label",
            "gold_earliest_bad_step",
            "final_answer_correct",
        }

        self.assertEqual(len(inputs), 300)
        self.assertEqual(len({row["id"] for row in inputs}), 300)
        self.assertTrue(all(gold_fields.isdisjoint(row) for row in inputs))
        self.assertEqual(manifest["records_per_task"], 100)
        self.assertEqual(manifest["inputs_sha256"], sha256(INPUTS))
        self.assertEqual(manifest["labels_sha256"], sha256(LABELS))
        self.assertEqual(
            manifest["policies_frozen_before_detector_and_gpt_5_5_generation"]["performance"]["budget"],
            251,
        )

    def test_configs_share_the_frozen_cohort_and_protocol(self) -> None:
        detector = yaml.safe_load(DETECTOR_CONFIG.read_text(encoding="utf-8"))
        generation = yaml.safe_load(GENERATION_CONFIG.read_text(encoding="utf-8"))

        self.assertEqual(detector["dataset_path"], generation["dataset_path"])
        self.assertEqual(
            detector["experiment"]["protocol_manifest_sha256"],
            generation["experiment"]["protocol_manifest_sha256"],
        )
        self.assertEqual(detector["execution"]["max_concurrency"], 1)
        self.assertEqual(generation["model"]["max_output_tokens"], 3200)
        self.assertEqual(generation["model"]["name"], "gpt-5.5-2026-04-23")


if __name__ == "__main__":
    unittest.main()

