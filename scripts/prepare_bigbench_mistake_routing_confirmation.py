from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.bigbench_mistake import GOLD_FIELDS, PINNED_REVISION, SOURCE_TASKS
from src.io_utils import read_jsonl, write_json_atomic, write_jsonl


DEFAULT_SEED = 20261018
DEFAULT_PER_TASK = 100


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_key(record_id: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{record_id}".encode("utf-8")).hexdigest()


def blind_record(record: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in record.items() if key not in GOLD_FIELDS}


def label_record(record: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "id": record["id"],
        "gold_answer": record["gold_answer"],
        "gold_label": record["gold_label"],
        "gold_earliest_bad_step": record["gold_earliest_bad_step"],
        "final_answer_correct": record["final_answer_correct"],
    }


def select_reserve_records(
    *,
    prepared_by_task: Mapping[str, Sequence[Mapping[str, Any]]],
    excluded_ids: set[str],
    seed: int,
    per_task: int,
) -> list[Dict[str, Any]]:
    require(per_task > 0, "per_task must be positive")
    selected: list[Dict[str, Any]] = []
    for task in SOURCE_TASKS:
        available = [
            dict(record)
            for record in prepared_by_task[task]
            if str(record["id"]) not in excluded_ids
        ]
        require(
            len(available) >= per_task,
            f"{task}: only {len(available)} untouched records remain",
        )
        ranked = sorted(
            available,
            key=lambda record: stable_key(str(record["id"]), seed),
        )
        selected.extend(ranked[:per_task])
    return sorted(
        selected,
        key=lambda record: stable_key(str(record["id"]), seed),
    )


def prepare_confirmation(
    *,
    prepared_dir: Path,
    prior_development_path: Path,
    prior_heldout_inputs_path: Path,
    output_dir: Path,
    seed: int = DEFAULT_SEED,
    per_task: int = DEFAULT_PER_TASK,
    overwrite: bool = False,
) -> Dict[str, Any]:
    inputs_path = output_dir / "routing_confirmation_300_inputs.jsonl"
    labels_path = output_dir / "routing_confirmation_300_labels.jsonl"
    manifest_path = output_dir / "routing_confirmation_300_manifest.json"
    for path in (inputs_path, labels_path, manifest_path):
        if path.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite frozen artifact: {path}")

    development = list(read_jsonl(prior_development_path))
    heldout = list(read_jsonl(prior_heldout_inputs_path))
    excluded_ids = {str(row["id"]) for row in development + heldout}
    require(len(excluded_ids) == len(development) + len(heldout), "Prior splits overlap")

    prepared_by_task = {
        task: list(read_jsonl(prepared_dir / f"{task}.jsonl"))
        for task in SOURCE_TASKS
    }
    selected = select_reserve_records(
        prepared_by_task=prepared_by_task,
        excluded_ids=excluded_ids,
        seed=seed,
        per_task=per_task,
    )
    selected_ids = {str(row["id"]) for row in selected}
    require(selected_ids.isdisjoint(excluded_ids), "Confirmation split overlaps prior data")
    require(len(selected_ids) == per_task * len(SOURCE_TASKS), "Duplicate selected ids")

    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(inputs_path, (blind_record(row) for row in selected))
    write_jsonl(labels_path, (label_record(row) for row in selected))
    require(
        all(GOLD_FIELDS.isdisjoint(row) for row in read_jsonl(inputs_path)),
        "Blinded confirmation inputs contain gold fields",
    )

    manifest = {
        "protocol": "stepguard_bigbench_mistake_cross_tier_routing_confirmation",
        "protocol_version": 1,
        "dataset": "BIG-Bench Mistake",
        "dataset_revision": PINNED_REVISION,
        "tasks": list(SOURCE_TASKS),
        "records": len(selected),
        "records_per_task": per_task,
        "selection_seed": seed,
        "selection": (
            "exclude all prior development and held-out ids; within each task rank "
            "remaining records by sha256(seed:id), select the first configured count, "
            "then interleave all selected records by the same stable key without outcome stratification"
        ),
        "prior_records_excluded": len(excluded_ids),
        "gold_blinded": True,
        "policies_frozen_before_detector_and_gpt_5_5_generation": {
            "budget": {"selector": "verifier_threshold", "threshold": 0.05},
            "balanced": {"selector": "verifier_threshold", "threshold": 0.01},
            "performance": {
                "selector": "risk_nli_ranked_budget",
                "budget": 251,
                "derivation": "nearest whole-record transfer of 335/400 MATH coverage",
            },
        },
        "ranking_contract": (
            "descending maximum verifier risk; descending maximum local NLI contradiction "
            "as a tie-breaker; ascending record id as final deterministic tie-breaker"
        ),
        "candidate_contract": {
            "model": "gpt-5.5-2026-04-23",
            "reasoning_effort": "medium",
            "max_output_tokens": 3200,
            "one_candidate_per_record": True,
        },
        "reporting_contract": {
            "primary_comparison": "performance mode versus unconditional GPT-5.5",
            "report_all_frozen_modes": True,
            "report_pooled_and_per_task_accuracy": True,
            "report_correct_to_wrong_and_wrong_to_correct": True,
            "selective_generation_cost": "pooled mean estimate unless per-record usage becomes available",
            "do_not_retune_on_confirmation_outcomes": True,
        },
        "inputs_path": str(inputs_path),
        "inputs_sha256": sha256_file(inputs_path),
        "labels_path": str(labels_path),
        "labels_sha256": sha256_file(labels_path),
        "record_ids_sha256": hashlib.sha256(
            "\n".join(str(row["id"]) for row in selected).encode("utf-8")
        ).hexdigest(),
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze an untouched BIG-Bench Mistake routing confirmation split"
    )
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--prior-development", type=Path, required=True)
    parser.add_argument("--prior-heldout-inputs", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--per-task", type=int, default=DEFAULT_PER_TASK)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    manifest = prepare_confirmation(
        prepared_dir=args.prepared_dir,
        prior_development_path=args.prior_development,
        prior_heldout_inputs_path=args.prior_heldout_inputs,
        output_dir=args.output_dir,
        seed=args.seed,
        per_task=args.per_task,
        overwrite=args.overwrite,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

