from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.bigbench_mistake import GOLD_FIELDS, PINNED_REVISION
from scripts.prepare_processbench_math_challenge import (
    attach_frozen_detector_scores,
)
from src.io_utils import read_jsonl, write_json_atomic, write_jsonl
from src.task_profiles import answers_match


PROTOCOL_VERSION = 1


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_intervention_inputs(
    *,
    inputs_path: Path,
    predictions_path: Path,
    labels_path: Path,
    output_dir: Path,
    expected_records: int = 300,
    expected_triggers: int = 196,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Attach frozen blind scores while keeping intervention inputs gold-free."""
    output_dir.mkdir(parents=True, exist_ok=True)
    scored_path = output_dir / "heldout_300_task_guided_scored_inputs.jsonl"
    manifest_path = output_dir / "intervention_manifest.json"
    for path in (scored_path, manifest_path):
        if path.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite frozen artifact: {path}")

    input_rows = list(read_jsonl(inputs_path))
    prediction_rows = list(read_jsonl(predictions_path))
    require(len(input_rows) == expected_records, "Unexpected input record count")
    require(
        len(prediction_rows) == expected_records,
        "Unexpected prediction record count",
    )
    require(
        all(GOLD_FIELDS.isdisjoint(row) for row in input_rows),
        "Intervention inputs contain gold fields",
    )
    require(
        all(GOLD_FIELDS.isdisjoint(row) for row in prediction_rows),
        "Blind detector predictions contain gold fields",
    )

    attach_frozen_detector_scores(
        inputs_path=inputs_path,
        predictions_path=predictions_path,
        output_path=scored_path,
        overwrite=overwrite,
    )
    scored_rows = list(read_jsonl(scored_path))
    require(
        all(GOLD_FIELDS.isdisjoint(row) for row in scored_rows),
        "Scored intervention inputs contain gold fields",
    )
    triggers = sum(
        row["candidate_pool"]["original_score"].get("earliest_bad_step")
        is not None
        for row in scored_rows
    )
    require(
        triggers == expected_triggers,
        f"Expected {expected_triggers} frozen triggers, found {triggers}",
    )

    manifest = {
        "protocol": "stepguard_bigbench_mistake_nonmath_intervention",
        "protocol_version": PROTOCOL_VERSION,
        "benchmark_revision": PINNED_REVISION,
        "role": "secondary_post_detector_unblinding_intervention_extension",
        "records": expected_records,
        "frozen_triggers": triggers,
        "tasks": [
            "logical_deduction",
            "tracking_shuffled_objects",
            "word_sorting",
        ],
        "detector": {
            "variant": "task_guided_v2",
            "risk_formula": "verifier_only",
            "risk_threshold": 0.05,
            "prompt_contract": "bigbench_task_guided_probability_array_v2",
        },
        "candidate_protocol": {
            "candidates_per_trigger": 1,
            "modes": ["suffix_repair", "full_regeneration"],
            "acceptance_policies": [
                "risk_only",
                "strict_judge_guard",
                "judge_guard",
                "oracle_guard",
            ],
            "support_tolerance": 0.05,
            "max_regression_risk": 0.35,
            "improvement_threshold": 0.02,
        },
        "timing_disclosure": (
            "The detector comparison was unblinded before this candidate study "
            "was specified. Candidate modes, policies, and measurements were "
            "frozen before candidate generation and candidate outcome analysis."
        ),
        "blinding": {
            "candidate_generation_inputs_omit_gold": True,
            "gold_fields": sorted(GOLD_FIELDS),
            "gold_join_after_candidate_freeze": True,
        },
        "inputs": {
            "path": str(inputs_path),
            "sha256": sha256_file(inputs_path),
        },
        "predictions": {
            "path": str(predictions_path),
            "sha256": sha256_file(predictions_path),
        },
        "scored_inputs": {
            "path": str(scored_path),
            "sha256": sha256_file(scored_path),
        },
        "labels": {
            "path": str(labels_path),
            "sha256": sha256_file(labels_path),
        },
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


def join_gold(
    *,
    candidate_pool_path: Path,
    labels_path: Path,
    output_path: Path,
    overwrite: bool = False,
) -> int:
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite unblinded candidate pool: {output_path}"
        )
    candidate_rows = list(read_jsonl(candidate_pool_path))
    label_rows = list(read_jsonl(labels_path))
    labels_by_id = {str(row["id"]): dict(row) for row in label_rows}
    require(len(labels_by_id) == len(label_rows), "Labels contain duplicate ids")
    require(
        {str(row["id"]) for row in candidate_rows} == set(labels_by_id),
        "Candidate-pool ids do not match label ids",
    )

    unblinded = []
    for record in candidate_rows:
        record_id = str(record["id"])
        labels = labels_by_id[record_id]
        require(
            answers_match(
                "bigbench_mistake",
                record.get("model_answer"),
                labels.get("gold_answer"),
            )
            == bool(labels.get("final_answer_correct")),
            f"{record_id}: original answer disagrees with frozen correctness",
        )
        merged = dict(record)
        merged.update(labels)
        unblinded.append(merged)

    write_jsonl(output_path, unblinded)
    return len(unblinded)


def _prepare(args: argparse.Namespace) -> None:
    manifest = prepare_intervention_inputs(
        inputs_path=args.inputs,
        predictions_path=args.predictions,
        labels_path=args.labels,
        output_dir=args.output_dir,
        expected_records=args.expected_records,
        expected_triggers=args.expected_triggers,
        overwrite=args.overwrite,
    )
    print(json.dumps(manifest, indent=2))


def _join(args: argparse.Namespace) -> None:
    records = join_gold(
        candidate_pool_path=args.candidate_pool,
        labels_path=args.labels,
        output_path=args.output,
        overwrite=args.overwrite,
    )
    print(json.dumps({"records": records, "output": str(args.output)}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Freeze and unblind the BIG-Bench Mistake intervention study",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--inputs", type=Path, required=True)
    prepare.add_argument("--predictions", type=Path, required=True)
    prepare.add_argument("--labels", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--expected-records", type=int, default=300)
    prepare.add_argument("--expected-triggers", type=int, default=196)
    prepare.add_argument("--overwrite", action="store_true")
    prepare.set_defaults(handler=_prepare)

    join = subparsers.add_parser("join-gold")
    join.add_argument("--candidate-pool", type=Path, required=True)
    join.add_argument("--labels", type=Path, required=True)
    join.add_argument("--output", type=Path, required=True)
    join.add_argument("--overwrite", action="store_true")
    join.set_defaults(handler=_join)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()

