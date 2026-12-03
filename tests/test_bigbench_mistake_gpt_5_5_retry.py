from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.prepare_bigbench_mistake_gpt_5_5_retry import prepare_retry
from src.io_utils import write_json_atomic, write_jsonl
from scripts.analyze_processbench_math_challenge import sha256_file


class BigBenchMistakeGpt55RetryTests(unittest.TestCase):
    def test_retry_selects_only_blind_incomplete_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            inputs_path = root / "inputs.jsonl"
            generated_path = root / "generated.jsonl"
            metrics_path = root / "metrics.json"
            rows = [
                {
                    "id": f"id-{index}",
                    "question": "words",
                    "metadata": {"bigbench_mistake_task": "word_sorting"},
                }
                for index in range(3)
            ]
            generated = [
                {**row, "model_trace": "" if index < 2 else "Step 1: ok"}
                for index, row in enumerate(rows)
            ]
            write_jsonl(inputs_path, rows)
            write_jsonl(generated_path, generated)
            write_json_atomic(metrics_path, {"totals": {}})

            result = prepare_retry(
                inputs_path=inputs_path,
                inputs_sha256=sha256_file(inputs_path),
                generated_path=generated_path,
                generated_sha256=sha256_file(generated_path),
                metrics_path=metrics_path,
                metrics_sha256=sha256_file(metrics_path),
                output_dir=root / "out",
                expected_incomplete=2,
            )
            retry_rows = [
                json.loads(line)
                for line in (root / "out" / "routing_confirmation_gpt_5_5_retry100_inputs.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual([row["id"] for row in retry_rows], ["id-0", "id-1"])
            self.assertFalse(result["receipt"]["gold_accessed"])


if __name__ == "__main__":
    unittest.main()

