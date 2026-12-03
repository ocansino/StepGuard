from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_processbench_math_challenge import require, sha256_file
from src.io_utils import read_jsonl, write_json_atomic, write_jsonl


GOLD_FIELDS = {
    "gold_answer",
    "gold_label",
    "gold_earliest_bad_step",
    "final_answer_correct",
}


def prepare_retry(
    *,
    inputs_path: Path,
    inputs_sha256: str,
    generated_path: Path,
    generated_sha256: str,
    metrics_path: Path,
    metrics_sha256: str,
    output_dir: Path,
    expected_incomplete: int = 100,
    expected_task: str = "word_sorting",
    overwrite: bool = False,
) -> Dict[str, Any]:
    require(sha256_file(inputs_path) == inputs_sha256.lower(), "Input hash mismatch")
    require(
        sha256_file(generated_path) == generated_sha256.lower(),
        "Generation hash mismatch",
    )
    require(sha256_file(metrics_path) == metrics_sha256.lower(), "Metrics hash mismatch")

    inputs = list(read_jsonl(inputs_path))
    generated = list(read_jsonl(generated_path))
    require(len(inputs) == len(generated), "Input/generation record counts differ")
    input_by_id = {str(row["id"]): row for row in inputs}
    require(len(input_by_id) == len(inputs), "Input ids are not unique")
    require(
        {str(row["id"]) for row in generated} == set(input_by_id),
        "Input/generation ids differ",
    )
    require(
        all(GOLD_FIELDS.isdisjoint(row) for row in inputs + generated),
        "Gold fields leaked before retry preparation",
    )

    incomplete = [
        row for row in generated if not str(row.get("model_trace", "")).strip()
    ]
    require(
        len(incomplete) == expected_incomplete,
        f"Expected {expected_incomplete} incomplete rows, found {len(incomplete)}",
    )
    incomplete_ids = [str(row["id"]) for row in incomplete]
    tasks = {
        str(row.get("metadata", {}).get("bigbench_mistake_task"))
        for row in incomplete
    }
    require(tasks == {expected_task}, f"Unexpected incomplete task set: {tasks}")

    retry_rows = [input_by_id[record_id] for record_id in incomplete_ids]
    retry_path = output_dir / "routing_confirmation_gpt_5_5_retry100_inputs.jsonl"
    manifest_path = output_dir / "routing_confirmation_gpt_5_5_retry100_manifest.json"
    receipt_path = output_dir / "routing_confirmation_pre_unblinding_receipt.json"
    for path in (retry_path, manifest_path, receipt_path):
        if path.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite frozen artifact: {path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(retry_path, retry_rows)
    manifest = {
        "protocol": "bigbench_mistake_gpt_5_5_output_budget_retry_v1",
        "timing": "specified after blind completion audit and before label access",
        "selection": "all and only empty responses from the frozen 3200-token run",
        "records": len(retry_rows),
        "task": expected_task,
        "record_ids": incomplete_ids,
        "gold_blinded": True,
        "primary_run_preserved": True,
        "model": "gpt-5.5-2026-04-23",
        "reasoning_effort": "medium",
        "original_max_output_tokens": 3200,
        "retry_max_output_tokens": 6400,
        "prompt_unchanged": True,
        "reporting_rule": (
            "report the original cap-failure rate and the recovered two-pass result; "
            "do not silently replace or overwrite the first-pass outputs"
        ),
        "retry_inputs_path": str(retry_path),
        "retry_inputs_sha256": sha256_file(retry_path),
    }
    receipt = {
        "protocol": "stepguard_bigbench_mistake_cross_tier_routing_confirmation",
        "stage": "pre_unblinding_after_initial_execution",
        "gold_accessed": False,
        "detector_predictions": {
            "records": 300,
            "sha256": "523b7becab4db6a4471ef1107b68994d4c696cce6195b9b9aab93b10e8756bf2",
        },
        "detector_metrics": {
            "sha256": "30bf715683d92c193daf0505cd6650943411eed79ac3f727d692b4dcaed3b1dd",
            "completed_provider_calls": 300,
            "output_token_limit_hits": 0,
        },
        "gpt_5_5_generation": {
            "records": 300,
            "sha256": generated_sha256.lower(),
            "completed": 200,
            "output_token_limit_hits": expected_incomplete,
            "incomplete_task": expected_task,
        },
        "protocol_amendment": manifest,
    }
    write_json_atomic(manifest_path, manifest)
    write_json_atomic(receipt_path, receipt)
    return {"manifest": manifest, "receipt": receipt}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze the blind GPT-5.5 output-budget retry for BIG-Bench Mistake"
    )
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--inputs-sha256", required=True)
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--generated-sha256", required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--metrics-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-incomplete", type=int, default=100)
    parser.add_argument("--expected-task", default="word_sorting")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    result = prepare_retry(
        inputs_path=args.inputs,
        inputs_sha256=args.inputs_sha256,
        generated_path=args.generated,
        generated_sha256=args.generated_sha256,
        metrics_path=args.metrics,
        metrics_sha256=args.metrics_sha256,
        output_dir=args.output_dir,
        expected_incomplete=args.expected_incomplete,
        expected_task=args.expected_task,
        overwrite=args.overwrite,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

