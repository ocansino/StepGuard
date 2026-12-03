import hashlib
import unittest
from pathlib import Path

from src.config import load_config
from src.io_utils import read_json, read_jsonl


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATHS = (
    ROOT
    / "configs"
    / "processbench_math_numeric_openai_100_selected_verifier_suffix_one_shot_v1.yaml",
    ROOT
    / "configs"
    / "processbench_math_numeric_openai_100_selected_verifier_full_regeneration_one_shot_v1.yaml",
)
DETECTOR_CONFIG_PATH = (
    ROOT
    / "configs"
    / "processbench_math_numeric_openai_100_detector_transfer_v1.yaml"
)
CONFIRMATORY_DETECTOR_CONFIG_PATH = (
    ROOT
    / "configs"
    / "processbench_math_numeric_openai_400_confirmatory_detector_transfer_v1.yaml"
)
CONFIRMATORY_SUFFIX_CONFIG_PATH = (
    ROOT
    / "configs"
    / "processbench_math_numeric_openai_400_confirmatory_selected_verifier_suffix_one_shot_v1.yaml"
)
CONFIRMATORY_FULL_CONFIG_PATH = (
    ROOT
    / "configs"
    / "processbench_math_numeric_openai_400_confirmatory_selected_verifier_full_regeneration_one_shot_v1.yaml"
)
UNCONDITIONAL_COMPLETION_CONFIG_PATH = (
    ROOT
    / "configs"
    / "processbench_math_numeric_openai_400_confirmatory_unconditional_regeneration_completion_v1.yaml"
)
GPT_5_5_SMOKE_CONFIG_PATH = (
    ROOT
    / "configs"
    / "processbench_math_numeric_openai_gpt_5_5_smoke5_v1.yaml"
)
GPT_5_5_MAIN_CONFIG_PATH = (
    ROOT
    / "configs"
    / "processbench_math_numeric_openai_gpt_5_5_400_regeneration_v1.yaml"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ProcessBenchMathChallengeConfigTests(unittest.TestCase):
    def test_gpt_5_5_main_regeneration_freezes_untouched_confirmatory_cohort(self):
        config = load_config(GPT_5_5_MAIN_CONFIG_PATH).raw
        experiment = config["experiment"]
        main_path = ROOT / config["dataset_path"]
        main_rows = list(read_jsonl(main_path))
        smoke_config = load_config(GPT_5_5_SMOKE_CONFIG_PATH).raw
        smoke_rows = list(read_jsonl(ROOT / smoke_config["dataset_path"]))

        self.assertEqual(config["model"]["name"], "gpt-5.5-2026-04-23")
        self.assertEqual(config["model"]["reasoning_effort"], "medium")
        self.assertNotIn("temperature", config["model"])
        self.assertEqual(config["model"]["max_output_tokens"], 1600)
        self.assertEqual(config["candidate_generation"]["mode"], "full_regeneration")
        self.assertEqual(experiment["source_records"], 400)
        self.assertTrue(experiment["gold_blinded"])
        self.assertTrue(experiment["protocol_frozen_before_generation"])
        self.assertEqual(
            sha256_file(main_path),
            experiment["source_inputs_sha256"],
        )
        self.assertEqual(len(main_rows), 400)
        self.assertFalse(
            {row["id"] for row in main_rows}
            & {row["id"] for row in smoke_rows}
        )

        gold_fields = {
            "gold_answer",
            "gold_label",
            "gold_earliest_bad_step",
            "final_answer_correct",
        }
        self.assertTrue(all(not gold_fields.intersection(row) for row in main_rows))

    def test_gpt_5_5_smoke_is_pinned_blinded_and_disjoint_from_main_cohort(self):
        config = load_config(GPT_5_5_SMOKE_CONFIG_PATH).raw
        experiment = config["experiment"]
        smoke_path = ROOT / config["dataset_path"]
        smoke_rows = list(read_jsonl(smoke_path))
        main_config = load_config(CONFIRMATORY_DETECTOR_CONFIG_PATH).raw
        main_rows = list(read_jsonl(ROOT / main_config["dataset_path"]))

        self.assertEqual(config["model"]["name"], "gpt-5.5-2026-04-23")
        self.assertEqual(config["model"]["reasoning_effort"], "medium")
        self.assertEqual(config["model"]["max_output_tokens"], 1600)
        self.assertEqual(config["execution"]["max_concurrency"], 1)
        self.assertEqual(experiment["records"], 5)
        self.assertTrue(experiment["gold_blinded"])
        self.assertTrue(experiment["main_confirmatory_cohort_untouched"])
        self.assertEqual(
            sha256_file(smoke_path),
            experiment["smoke_inputs_sha256"],
        )
        self.assertEqual(len(smoke_rows), 5)
        self.assertFalse(
            {row["id"] for row in smoke_rows}
            & {row["id"] for row in main_rows}
        )

        gold_fields = {
            "gold_answer",
            "gold_label",
            "gold_earliest_bad_step",
            "final_answer_correct",
        }
        self.assertTrue(all(not gold_fields.intersection(row) for row in smoke_rows))

    def test_configs_freeze_the_same_zero_shot_detector_and_candidate_budget(self):
        configs = [load_config(path).raw for path in CONFIG_PATHS]
        self.assertEqual(
            [config["candidate_generation"]["mode"] for config in configs],
            ["suffix_repair", "full_regeneration"],
        )

        for config in configs:
            experiment = config["experiment"]
            self.assertEqual(
                experiment["protocol_id"],
                "processbench_math_numeric_challenge_v1",
            )
            self.assertEqual(experiment["source_records"], 100)
            self.assertEqual(
                experiment["detector_selection_source"],
                "processbench_gsm8k_development_100",
            )
            self.assertFalse(experiment["math_recalibration"])
            self.assertTrue(experiment["candidate_gold_blinded"])
            self.assertEqual(config["model"]["provider"], "openai")
            self.assertEqual(
                config["model"]["name"],
                "gpt-5.4-mini-2026-03-17",
            )
            self.assertEqual(config["model"]["max_output_tokens"], 1600)
            self.assertEqual(config["scoring"]["risk_formula"], "verifier_only")
            self.assertEqual(config["scoring"]["risk_threshold"], 0.05)
            self.assertEqual(config["scoring"]["max_iters"], 1)
            self.assertEqual(config["repair_acceptance"]["mode"], "judge_guard")

        self.assertTrue(configs[0]["experiment"]["reuse_original_scores"])
        self.assertTrue(configs[1]["experiment"]["reuse_original_scores"])
        source_pool = ROOT / configs[1]["experiment"]["source_candidate_pool"]
        self.assertEqual(
            sha256_file(source_pool),
            configs[1]["experiment"]["source_candidate_pool_sha256"],
        )
        self.assertEqual(ROOT / configs[1]["dataset_path"], source_pool)

    def test_detector_config_is_blinded_zero_shot_transfer(self):
        config = load_config(DETECTOR_CONFIG_PATH).raw
        processbench = config["processbench"]
        self.assertEqual(config["model"]["name"], "gpt-5.4-mini-2026-03-17")
        self.assertEqual(config["model"]["temperature"], 0.0)
        self.assertEqual(config["scoring"]["risk_formula"], "verifier_only")
        self.assertEqual(config["scoring"]["risk_threshold"], 0.05)
        self.assertEqual(config["execution"]["max_concurrency"], 1)
        self.assertTrue(processbench["strict_provider_errors"])
        self.assertTrue(processbench["blinded"])
        self.assertEqual(processbench["expected_records"], 100)
        self.assertEqual(
            processbench["detector_selection_source"],
            "processbench_gsm8k_development_100",
        )

    def test_confirmatory_detector_config_is_frozen_and_disjoint_from_pilot(self):
        config = load_config(CONFIRMATORY_DETECTOR_CONFIG_PATH).raw
        processbench = config["processbench"]
        self.assertEqual(config["model"]["name"], "gpt-5.4-mini-2026-03-17")
        self.assertEqual(config["model"]["temperature"], 0.0)
        self.assertEqual(config["scoring"]["risk_formula"], "verifier_only")
        self.assertEqual(config["scoring"]["risk_threshold"], 0.05)
        self.assertEqual(config["execution"]["max_concurrency"], 1)
        self.assertEqual(processbench["cohort_role"], "primary_confirmatory")
        self.assertEqual(processbench["expected_records"], 400)
        self.assertTrue(processbench["strict_provider_errors"])
        self.assertTrue(processbench["blinded"])

        confirmatory_path = ROOT / config["dataset_path"]
        confirmatory_rows = list(read_jsonl(confirmatory_path))
        pilot_rows = list(
            read_jsonl(
                ROOT
                / "data"
                / "prepared"
                / "processbench"
                / "math_numeric_challenge_v1"
                / "math_numeric_challenge_100_inputs.jsonl"
            )
        )
        self.assertEqual(len(confirmatory_rows), 400)
        self.assertEqual(
            sha256_file(confirmatory_path),
            processbench["challenge_inputs_sha256"],
        )
        self.assertFalse(
            {row["id"] for row in confirmatory_rows}
            & {row["id"] for row in pilot_rows}
        )
        gold_fields = {
            "gold_answer",
            "gold_label",
            "gold_earliest_bad_step",
            "final_answer_correct",
        }
        self.assertTrue(
            all(not gold_fields.intersection(row) for row in confirmatory_rows)
        )

    def test_confirmatory_suffix_config_pins_blinded_detector_handoff(self):
        config = load_config(CONFIRMATORY_SUFFIX_CONFIG_PATH).raw
        experiment = config["experiment"]
        scored_path = ROOT / config["dataset_path"]
        predictions_path = ROOT / experiment["source_detector_predictions"]

        self.assertEqual(experiment["cohort_role"], "primary_confirmatory")
        self.assertEqual(experiment["source_records"], 400)
        self.assertEqual(experiment["expected_triggers"], 215)
        self.assertFalse(experiment["math_recalibration"])
        self.assertTrue(experiment["candidate_gold_blinded"])
        self.assertTrue(experiment["protocol_frozen_before_gold_join"])
        self.assertTrue(experiment["reuse_original_scores"])
        self.assertEqual(config["candidate_generation"]["mode"], "suffix_repair")
        self.assertEqual(config["scoring"]["risk_formula"], "verifier_only")
        self.assertEqual(config["scoring"]["risk_threshold"], 0.05)
        self.assertEqual(config["scoring"]["max_iters"], 1)
        self.assertEqual(config["repair_acceptance"]["mode"], "judge_guard")
        self.assertEqual(sha256_file(scored_path), experiment["scored_inputs_sha256"])
        self.assertEqual(
            sha256_file(predictions_path),
            experiment["source_detector_predictions_sha256"],
        )

        rows = list(read_jsonl(scored_path))
        self.assertEqual(len(rows), 400)
        self.assertEqual(
            sum(
                row["candidate_pool"]["original_score"]["earliest_bad_step"]
                is not None
                for row in rows
            ),
            215,
        )
        gold_fields = {
            "gold_answer",
            "gold_label",
            "gold_earliest_bad_step",
            "final_answer_correct",
        }
        self.assertTrue(all(not gold_fields.intersection(row) for row in rows))

    def test_confirmatory_full_config_pins_suffix_pool_and_trigger_set(self):
        config = load_config(CONFIRMATORY_FULL_CONFIG_PATH).raw
        experiment = config["experiment"]
        source_path = ROOT / experiment["source_candidate_pool"]

        self.assertEqual(ROOT / config["dataset_path"], source_path)
        self.assertEqual(experiment["cohort_role"], "paired_confirmatory_baseline")
        self.assertEqual(experiment["source_records"], 400)
        self.assertEqual(experiment["expected_triggers"], 215)
        self.assertFalse(experiment["math_recalibration"])
        self.assertTrue(experiment["candidate_gold_blinded"])
        self.assertTrue(experiment["protocol_frozen_before_gold_join"])
        self.assertTrue(experiment["reuse_original_scores"])
        self.assertEqual(config["candidate_generation"]["mode"], "full_regeneration")
        self.assertEqual(config["scoring"]["risk_formula"], "verifier_only")
        self.assertEqual(config["scoring"]["risk_threshold"], 0.05)
        self.assertEqual(config["scoring"]["max_iters"], 1)
        self.assertEqual(config["repair_acceptance"]["mode"], "judge_guard")
        self.assertEqual(
            sha256_file(source_path),
            experiment["source_candidate_pool_sha256"],
        )

        rows = list(read_jsonl(source_path))
        self.assertEqual(len(rows), 400)
        self.assertEqual(
            sum(bool(row["candidate_pool"]["proposals"]) for row in rows),
            215,
        )
        gold_fields = {
            "gold_answer",
            "gold_label",
            "gold_earliest_bad_step",
            "final_answer_correct",
        }
        self.assertTrue(all(not gold_fields.intersection(row) for row in rows))

    def test_unconditional_completion_config_covers_detector_negative_complement(self):
        config = load_config(UNCONDITIONAL_COMPLETION_CONFIG_PATH).raw
        experiment = config["experiment"]
        input_path = ROOT / config["dataset_path"]
        existing_pool_path = ROOT / experiment["existing_triggered_candidate_pool"]

        self.assertEqual(experiment["source_records"], 400)
        self.assertEqual(experiment["generated_records"], 185)
        self.assertEqual(experiment["existing_triggered_candidates"], 215)
        self.assertTrue(experiment["gold_blinded"])
        self.assertEqual(config["model"]["name"], "gpt-5.4-mini-2026-03-17")
        self.assertEqual(config["model"]["temperature"], 0.2)
        self.assertEqual(config["model"]["max_output_tokens"], 1600)
        self.assertEqual(config["candidate_generation"]["mode"], "full_regeneration")
        self.assertEqual(sha256_file(input_path), experiment["generation_inputs_sha256"])
        self.assertEqual(
            sha256_file(existing_pool_path),
            experiment["existing_triggered_candidate_pool_sha256"],
        )

        rows = list(read_jsonl(input_path))
        self.assertEqual(len(rows), 185)
        self.assertTrue(
            all(
                row["candidate_pool"]["original_score"]["earliest_bad_step"]
                is None
                for row in rows
            )
        )
        gold_fields = {
            "gold_answer",
            "gold_label",
            "gold_earliest_bad_step",
            "final_answer_correct",
        }
        self.assertTrue(all(not gold_fields.intersection(row) for row in rows))

    def test_frozen_challenge_matches_manifest_and_config_hashes(self):
        config = load_config(CONFIG_PATHS[0]).raw
        experiment = config["experiment"]
        manifest_path = ROOT / experiment["challenge_manifest"]
        manifest = read_json(manifest_path)
        inputs_path = ROOT / manifest["inputs_path"]
        scored_inputs_path = ROOT / config["dataset_path"]
        gold_path = ROOT / manifest["gold_path"]

        self.assertEqual(sha256_file(inputs_path), experiment["challenge_inputs_sha256"])
        self.assertEqual(
            sha256_file(scored_inputs_path),
            experiment["scored_inputs_sha256"],
        )
        self.assertEqual(sha256_file(gold_path), experiment["challenge_gold_sha256"])
        self.assertEqual(len(list(read_jsonl(inputs_path))), 100)
        self.assertEqual(len(list(read_jsonl(scored_inputs_path))), 100)
        self.assertEqual(len(list(read_jsonl(gold_path))), 100)
        self.assertEqual(manifest["record_ids"], [row["id"] for row in read_jsonl(inputs_path)])
        self.assertEqual(
            manifest["record_ids"],
            [row["id"] for row in read_jsonl(scored_inputs_path)],
        )

        gold_fields = {
            "gold_answer",
            "gold_label",
            "gold_earliest_bad_step",
            "final_answer_correct",
        }
        for row in read_jsonl(inputs_path):
            self.assertFalse(gold_fields.intersection(row))
        for row in read_jsonl(scored_inputs_path):
            self.assertFalse(gold_fields.intersection(row))


if __name__ == "__main__":
    unittest.main()
