import hashlib
import unittest
from pathlib import Path

from scripts.bigbench_mistake import GOLD_FIELDS, PINNED_REVISION
from scripts.processbench_runner import (
    BIGBENCH_TASK_GUIDED_VERIFIER_PROMPT_CONTRACT,
    validate_runtime_config,
)
from src.config import load_config
from src.io_utils import read_jsonl


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = (
    ROOT
    / "configs"
    / "bigbench_mistake_nonmath_openai_gpt_5_4_mini_development_100_zero_shot_v1.yaml",
    ROOT
    / "configs"
    / "bigbench_mistake_nonmath_openai_gpt_5_4_mini_heldout_300_zero_shot_v1.yaml",
)
TASK_GUIDED_CONFIGS = (
    ROOT
    / "configs"
    / "bigbench_mistake_nonmath_openai_gpt_5_4_mini_development_100_task_guided_v2.yaml",
    ROOT
    / "configs"
    / "bigbench_mistake_nonmath_openai_gpt_5_4_mini_heldout_300_task_guided_v2.yaml",
)
INTERVENTION_CONFIGS = (
    ROOT
    / "configs"
    / "bigbench_mistake_nonmath_openai_300_task_guided_suffix_one_shot_v1.yaml",
    ROOT
    / "configs"
    / "bigbench_mistake_nonmath_openai_300_task_guided_full_regeneration_one_shot_v1.yaml",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class BigBenchMistakeConfigTests(unittest.TestCase):
    def test_intervention_configs_freeze_paired_candidate_protocol(self):
        suffix, full = [load_config(path) for path in INTERVENTION_CONFIGS]
        for config in (suffix, full):
            self.assertEqual(config.raw["task_profile"], "bigbench_mistake")
            self.assertEqual(config.raw["model"]["provider"], "openai")
            self.assertEqual(config.raw["model"]["max_output_tokens"], 1600)
            self.assertEqual(
                config.raw["verifier"]["prompt_contract"],
                BIGBENCH_TASK_GUIDED_VERIFIER_PROMPT_CONTRACT,
            )
            self.assertEqual(config.raw["verifier"]["max_output_tokens"], 400)
            self.assertEqual(config.raw["scoring"]["risk_threshold"], 0.05)
            self.assertEqual(config.raw["scoring"]["max_iters"], 1)
            self.assertEqual(config.raw["experiment"]["expected_triggers"], 196)
            self.assertTrue(config.raw["experiment"]["candidate_gold_blinded"])
        self.assertEqual(
            suffix.raw["candidate_generation"]["mode"], "suffix_repair"
        )
        self.assertEqual(
            full.raw["candidate_generation"]["mode"], "full_regeneration"
        )

    def test_intervention_scored_inputs_match_frozen_hash_and_are_gold_blind(self):
        suffix = load_config(INTERVENTION_CONFIGS[0])
        dataset_path = ROOT / suffix.dataset_path
        if not dataset_path.exists():
            self.skipTest("Ignored intervention artifacts are not installed")
        self.assertEqual(
            sha256(dataset_path),
            suffix.raw["experiment"]["scored_inputs_sha256"],
        )
        rows = list(read_jsonl(dataset_path))
        self.assertEqual(len(rows), 300)
        self.assertTrue(all(GOLD_FIELDS.isdisjoint(row) for row in rows))
        self.assertEqual(
            sum(
                row["candidate_pool"]["original_score"].get(
                    "earliest_bad_step"
                )
                is not None
                for row in rows
            ),
            196,
        )

    def test_full_regeneration_source_matches_frozen_suffix_pool_hash(self):
        full = load_config(INTERVENTION_CONFIGS[1])
        source_path = ROOT / full.raw["experiment"]["source_candidate_pool"]
        if not source_path.exists():
            self.skipTest("Ignored suffix candidate pool is not installed")
        self.assertEqual(
            sha256(source_path),
            full.raw["experiment"]["source_candidate_pool_sha256"],
        )
        rows = list(read_jsonl(source_path))
        self.assertEqual(len(rows), 300)
        self.assertTrue(all(GOLD_FIELDS.isdisjoint(row) for row in rows))
        self.assertEqual(
            sum(len(row["candidate_pool"]["proposals"]) for row in rows),
            196,
        )

    def test_task_guided_configs_freeze_one_controlled_prompt_change(self):
        development, heldout = [load_config(path) for path in TASK_GUIDED_CONFIGS]
        for config in (development, heldout):
            self.assertEqual(config.raw["task_profile"], "bigbench_mistake")
            self.assertEqual(config.raw["model"]["provider"], "openai")
            self.assertEqual(
                config.raw["processbench"]["verifier_prompt_contract"],
                BIGBENCH_TASK_GUIDED_VERIFIER_PROMPT_CONTRACT,
            )
            self.assertEqual(config.raw["scoring"]["risk_threshold"], 0.05)
            self.assertEqual(
                config.raw["processbench"]["verifier_max_output_tokens"],
                400,
            )
        self.assertFalse(development.raw["processbench"]["blinded"])
        self.assertTrue(heldout.raw["processbench"]["blinded"])

    def test_configs_freeze_the_same_zero_shot_detector(self):
        development, heldout = [load_config(path) for path in CONFIGS]
        for config in (development, heldout):
            self.assertEqual(config.raw["task_profile"], "bigbench_mistake")
            self.assertEqual(config.raw["model"]["provider"], "openai")
            self.assertEqual(
                config.raw["model"]["name"],
                "gpt-5.4-mini-2026-03-17",
            )
            self.assertEqual(config.raw["scoring"]["risk_formula"], "verifier_only")
            self.assertEqual(config.raw["scoring"]["risk_threshold"], 0.05)
            self.assertEqual(config.raw["processbench"]["revision"], PINNED_REVISION)
            self.assertEqual(config.raw["execution"]["max_concurrency"], 1)
            self.assertEqual(
                config.raw["processbench"]["verifier_max_output_tokens"],
                1600,
            )
        self.assertFalse(development.raw["processbench"]["blinded"])
        self.assertTrue(heldout.raw["processbench"]["blinded"])

    def test_local_frozen_artifacts_match_configured_hashes(self):
        for config_path in CONFIGS:
            config = load_config(config_path)
            dataset_path = ROOT / config.dataset_path
            if not dataset_path.exists():
                self.skipTest("Ignored BIG-Bench Mistake artifacts are not installed")
            self.assertEqual(
                sha256(dataset_path),
                config.raw["processbench"]["dataset_sha256"],
            )
            manifest_path = (
                ROOT / config.raw["processbench"]["protocol_manifest_path"]
            )
            self.assertEqual(
                sha256(manifest_path),
                config.raw["processbench"]["protocol_manifest_sha256"],
            )
            resolved = validate_runtime_config(config)
            self.assertEqual(resolved["task_profile"], "bigbench_mistake")

    def test_heldout_inputs_are_gold_blind(self):
        heldout = load_config(CONFIGS[1])
        dataset_path = ROOT / heldout.dataset_path
        if not dataset_path.exists():
            self.skipTest("Ignored BIG-Bench Mistake artifacts are not installed")
        rows = list(read_jsonl(dataset_path))
        self.assertEqual(len(rows), 300)
        self.assertTrue(all(GOLD_FIELDS.isdisjoint(row) for row in rows))


if __name__ == "__main__":
    unittest.main()
