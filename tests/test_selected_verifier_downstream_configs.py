import hashlib
import unittest
from pathlib import Path

from src.config import load_config
from src.io_utils import read_jsonl
from src.risk import rescore_frozen_trace_score


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATHS = (
    ROOT
    / "configs"
    / "strategyqa_openai_100_selected_verifier_suffix_one_shot_v1.yaml",
    ROOT
    / "configs"
    / "strategyqa_openai_extension_100_selected_verifier_suffix_one_shot_v1.yaml",
    ROOT
    / "configs"
    / "gsm8k_openai_100_selected_verifier_suffix_one_shot_v1.yaml",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class SelectedVerifierDownstreamConfigTests(unittest.TestCase):
    def test_configs_pin_protocol_and_selected_detector(self):
        run_names = set()
        for config_path in CONFIG_PATHS:
            config = load_config(config_path).raw
            experiment = config["experiment"]
            scoring = config["scoring"]

            self.assertEqual(
                experiment["protocol_id"],
                "selected_verifier_downstream_v1",
            )
            self.assertEqual(
                experiment["detector_selection_source"],
                "processbench_gsm8k_development_100",
            )
            self.assertTrue(experiment["reuse_original_scores"])
            self.assertEqual(config["model"]["provider"], "openai")
            self.assertEqual(
                config["model"]["name"],
                "gpt-5.4-mini-2026-03-17",
            )
            self.assertEqual(config["candidate_generation"]["mode"], "suffix_repair")
            self.assertEqual(scoring["risk_formula"], "verifier_only")
            self.assertEqual(scoring["risk_threshold"], 0.05)
            self.assertEqual(scoring["max_iters"], 1)
            self.assertEqual(config["repair_acceptance"]["mode"], "judge_guard")

            run_name = config["run_name"]
            self.assertNotIn(run_name, run_names)
            run_names.add(run_name)

    def test_frozen_sources_match_hash_counts_and_trigger_counts(self):
        for config_path in CONFIG_PATHS:
            config = load_config(config_path).raw
            experiment = config["experiment"]
            source_path = ROOT / experiment["source_candidate_pool"]

            self.assertEqual(
                sha256_file(source_path),
                experiment["source_candidate_pool_sha256"],
            )
            rows = list(read_jsonl(source_path))
            self.assertEqual(len(rows), experiment["source_records"])

            trigger_count = 0
            for row in rows:
                original_score = row["candidate_pool"]["original_score"]
                rescored = rescore_frozen_trace_score(
                    original_score,
                    scoring_cfg=config["scoring"],
                    tau=float(config["scoring"]["risk_threshold"]),
                )
                trigger_count += int(rescored["earliest_bad_step"] is not None)

            self.assertEqual(
                trigger_count,
                experiment["expected_initial_triggers"],
            )


if __name__ == "__main__":
    unittest.main()
