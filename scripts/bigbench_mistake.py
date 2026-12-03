from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.io_utils import read_jsonl, write_json_atomic, write_jsonl
from src.parsing import split_steps


DATASET_NAME = "BIG-Bench Mistake"
DATASET_REPOSITORY = "WHGTyen/BIG-Bench-Mistake"
PINNED_REVISION = "9b010ce17150b79411dc31659779d7524c03f436"
LICENSE = "Apache-2.0"
GENERATOR = "PaLM 2-L (Unicorn)"
PROTOCOL_VERSION = 1
DEFAULT_SEED = 20261016
SOURCE_TASKS = (
    "logical_deduction",
    "tracking_shuffled_objects",
    "word_sorting",
)
EXPECTED_SOURCE_RECORDS = {task: 300 for task in SOURCE_TASKS}
REQUIRED_FIELDS = {
    "input",
    "steps",
    "answer",
    "target",
    "mistake_index",
}
GOLD_FIELDS = {
    "gold_answer",
    "gold_label",
    "gold_earliest_bad_step",
    "final_answer_correct",
}

# Each task contributes 100 held-out records. Development is intentionally
# enriched for no-error traces because the source benchmark is strongly
# error-heavy and detector specificity otherwise cannot be measured reliably.
PROTOCOL_QUOTAS = {
    "development_100": {
        "logical_deduction": {"error": 32, "no_error": 2},
        "tracking_shuffled_objects": {"error": 21, "no_error": 12},
        "word_sorting": {"error": 21, "no_error": 12},
    },
    "heldout_300": {
        "logical_deduction": {"error": 97, "no_error": 3},
        "tracking_shuffled_objects": {"error": 86, "no_error": 14},
        "word_sorting": {"error": 86, "no_error": 14},
    },
}

_ANSWER_PREFIX_RE = re.compile(
    r"^(?:final\s+answer\s*:|the\s+answer\s+is)\s*",
    flags=re.IGNORECASE,
)
_MULTIPLE_CHOICE_RE = re.compile(r"^\(?([a-z])\)?[.]?$", re.IGNORECASE)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_answer(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    normalized = _ANSWER_PREFIX_RE.sub("", str(value).strip())
    normalized = " ".join(normalized.split()).strip(" \t\r\n`*_\"'")
    if not normalized:
        return None
    choice = _MULTIPLE_CHOICE_RE.fullmatch(normalized)
    if choice:
        return choice.group(1).upper()
    return normalized.casefold()


def validate_source_record(
    record: Mapping[str, Any],
    task: str,
    source_index: int,
) -> None:
    prefix = f"{task}/{source_index}"
    missing = REQUIRED_FIELDS.difference(record)
    _require(not missing, f"{prefix}: missing fields {sorted(missing)}")
    _require(
        isinstance(record["input"], str) and bool(record["input"].strip()),
        f"{prefix}: input must be a non-empty string",
    )
    steps = record["steps"]
    _require(
        isinstance(steps, list) and bool(steps),
        f"{prefix}: steps must be a non-empty list",
    )
    _require(
        all(isinstance(step, str) and bool(step.strip()) for step in steps),
        f"{prefix}: every step must be a non-empty string",
    )
    _require(
        record["answer"] is None or isinstance(record["answer"], str),
        f"{prefix}: answer must be null or a string",
    )
    _require(
        isinstance(record["target"], str) and bool(record["target"].strip()),
        f"{prefix}: target must be a non-empty string",
    )
    mistake_index = record["mistake_index"]
    _require(
        mistake_index is None
        or (
            isinstance(mistake_index, int)
            and not isinstance(mistake_index, bool)
            and 0 <= mistake_index < len(steps)
        ),
        (
            f"{prefix}: mistake_index must be null or a zero-based "
            "index within steps"
        ),
    )


def format_numbered_trace(steps: Sequence[str]) -> str:
    return "\n\n".join(
        f"Step {index}: {step.strip()}"
        for index, step in enumerate(steps, start=1)
    )


def convert_record(
    record: Mapping[str, Any],
    task: str,
    source_index: int,
    revision: str = PINNED_REVISION,
) -> Dict[str, Any]:
    _require(task in SOURCE_TASKS, f"Unsupported BIG-Bench Mistake task: {task}")
    validate_source_record(record, task, source_index)
    steps = list(record["steps"])
    model_trace = format_numbered_trace(steps)
    parsed_steps = split_steps(model_trace)
    _require(
        len(parsed_steps) == len(steps),
        (
            f"{task}/{source_index}: numbered trace parses into "
            f"{len(parsed_steps)} steps, expected {len(steps)}"
        ),
    )
    mistake_index = record["mistake_index"]
    gold_label = -1 if mistake_index is None else int(mistake_index)
    source_answer = record["answer"]
    model_answer = "" if source_answer is None else str(source_answer).strip()
    gold_answer = str(record["target"]).strip()
    return {
        "id": f"bigbench_mistake:{task}:{source_index:04d}",
        "task": "bigbench_mistake",
        "source": f"{DATASET_REPOSITORY}/{task}",
        "question": str(record["input"]).strip(),
        "model_trace": model_trace,
        "model_answer": model_answer,
        "gold_answer": gold_answer,
        "benchmark_steps": steps,
        "generator": GENERATOR,
        "gold_label": gold_label,
        "gold_earliest_bad_step": (
            None if gold_label == -1 else gold_label
        ),
        "final_answer_correct": (
            normalize_answer(model_answer) == normalize_answer(gold_answer)
        ),
        "metadata": {
            "bigbench_mistake_task": task,
            "source_index": source_index,
            "annotation": "human",
            "source_answer_missing": source_answer is None,
        },
        "benchmark": {
            "name": DATASET_NAME,
            "repository": DATASET_REPOSITORY,
            "revision": revision,
            "task": task,
            "source_index": source_index,
            "license": LICENSE,
            "label_indexing": "zero_based_minus_one_for_no_error",
        },
    }


def load_source(path: Path) -> List[Dict[str, Any]]:
    records = list(read_jsonl(path))
    _require(bool(records), f"{path}: source file is empty")
    return records


def prepare_task(
    *,
    source_path: Path,
    output_path: Path,
    task: str,
    revision: str = PINNED_REVISION,
    enforce_official_count: bool = True,
) -> Dict[str, Any]:
    _require(task in SOURCE_TASKS, f"Unsupported BIG-Bench Mistake task: {task}")
    records = load_source(source_path)
    if enforce_official_count:
        expected = EXPECTED_SOURCE_RECORDS[task]
        _require(
            len(records) == expected,
            f"{task}: found {len(records)} records, expected {expected}",
        )
    converted = [
        convert_record(record, task, index, revision)
        for index, record in enumerate(records)
    ]
    write_jsonl(output_path, converted)
    return {
        "task": task,
        "records": len(converted),
        "error_traces": sum(row["gold_label"] != -1 for row in converted),
        "no_error_traces": sum(row["gold_label"] == -1 for row in converted),
        "final_answer_correct": sum(
            bool(row["final_answer_correct"]) for row in converted
        ),
        "source_path": str(source_path),
        "source_sha256": _sha256(source_path),
        "output_path": str(output_path),
        "output_sha256": _sha256(output_path),
    }


def prepare_dataset(
    *,
    source_dir: Path,
    output_dir: Path,
) -> Dict[str, Any]:
    summaries = []
    for task in SOURCE_TASKS:
        summaries.append(
            prepare_task(
                source_path=source_dir / f"{task}.jsonl",
                output_path=output_dir / f"{task}.jsonl",
                task=task,
            )
        )
    manifest = {
        "benchmark": DATASET_NAME,
        "repository": DATASET_REPOSITORY,
        "revision": PINNED_REVISION,
        "license": LICENSE,
        "annotation_regime": "human",
        "excluded_task": {
            "name": "multistep_arithmetic",
            "reason": "excluded to isolate non-mathematical transfer",
        },
        "optional_extension": {
            "name": "dyck_languages",
            "reason": "kept separate because its labels are largely automatic",
        },
        "tasks": summaries,
    }
    write_json_atomic(output_dir / "source_manifest.json", manifest)
    return manifest


def _stable_key(record_id: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{record_id}".encode("utf-8")).hexdigest()


def _validate_quotas(
    quotas: Mapping[str, Mapping[str, Mapping[str, int]]],
) -> None:
    _require(bool(quotas), "Protocol quotas must not be empty")
    for partition, task_quotas in quotas.items():
        _require(bool(task_quotas), f"{partition}: task quotas must not be empty")
        _require(
            set(task_quotas) == set(SOURCE_TASKS),
            f"{partition}: quotas must cover exactly the three source tasks",
        )
        for task, strata in task_quotas.items():
            _require(
                set(strata) == {"error", "no_error"},
                f"{partition}/{task}: expected error and no_error quotas",
            )
            _require(
                all(
                    isinstance(value, int)
                    and not isinstance(value, bool)
                    and value >= 0
                    for value in strata.values()
                ),
                f"{partition}/{task}: quotas must be non-negative integers",
            )


def select_partitions(
    records_by_task: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    seed: int,
    quotas: Mapping[str, Mapping[str, Mapping[str, int]]] = PROTOCOL_QUOTAS,
) -> Dict[str, List[Dict[str, Any]]]:
    _validate_quotas(quotas)
    pools: Dict[str, Dict[str, List[Mapping[str, Any]]]] = {}
    all_ids = []
    for task in SOURCE_TASKS:
        records = list(records_by_task[task])
        task_ids = [str(record["id"]) for record in records]
        _require(
            len(task_ids) == len(set(task_ids)),
            f"{task}: duplicate prepared record ids",
        )
        all_ids.extend(task_ids)
        pools[task] = {
            "error": sorted(
                (row for row in records if row["gold_label"] != -1),
                key=lambda row: _stable_key(str(row["id"]), seed),
            ),
            "no_error": sorted(
                (row for row in records if row["gold_label"] == -1),
                key=lambda row: _stable_key(str(row["id"]), seed),
            ),
        }
    _require(len(all_ids) == len(set(all_ids)), "Prepared task ids overlap")

    offsets = {
        task: {"error": 0, "no_error": 0}
        for task in SOURCE_TASKS
    }
    selected: Dict[str, List[Dict[str, Any]]] = {}
    for partition, task_quotas in quotas.items():
        rows: List[Dict[str, Any]] = []
        for task in SOURCE_TASKS:
            for stratum in ("error", "no_error"):
                count = task_quotas[task][stratum]
                start = offsets[task][stratum]
                end = start + count
                source_pool = pools[task][stratum]
                _require(
                    end <= len(source_pool),
                    (
                        f"{partition}/{task}/{stratum}: requested through "
                        f"index {end}, only {len(source_pool)} available"
                    ),
                )
                rows.extend(dict(row) for row in source_pool[start:end])
                offsets[task][stratum] = end
        selected[partition] = sorted(
            rows,
            key=lambda row: _stable_key(str(row["id"]), seed),
        )
    selected_ids = [
        row["id"]
        for rows in selected.values()
        for row in rows
    ]
    _require(
        len(selected_ids) == len(set(selected_ids)),
        "Frozen protocol partitions overlap",
    )
    return selected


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


def _partition_summary(
    name: str,
    records: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    by_task = {}
    for task in SOURCE_TASKS:
        task_rows = [
            row
            for row in records
            if row["metadata"]["bigbench_mistake_task"] == task
        ]
        by_task[task] = {
            "records": len(task_rows),
            "error_traces": sum(row["gold_label"] != -1 for row in task_rows),
            "no_error_traces": sum(row["gold_label"] == -1 for row in task_rows),
        }
    return {
        "name": name,
        "records": len(records),
        "error_traces": sum(row["gold_label"] != -1 for row in records),
        "no_error_traces": sum(row["gold_label"] == -1 for row in records),
        "by_task": by_task,
    }


def freeze_protocol(
    *,
    prepared_dir: Path,
    output_dir: Path,
    seed: int = DEFAULT_SEED,
    quotas: Mapping[str, Mapping[str, Mapping[str, int]]] = PROTOCOL_QUOTAS,
    overwrite: bool = False,
) -> Dict[str, Any]:
    manifest_path = output_dir / "protocol_manifest.json"
    if manifest_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite frozen protocol: {manifest_path}"
        )
    records_by_task = {
        task: list(read_jsonl(prepared_dir / f"{task}.jsonl"))
        for task in SOURCE_TASKS
    }
    selected = select_partitions(records_by_task, seed=seed, quotas=quotas)
    output_dir.mkdir(parents=True, exist_ok=True)

    development = selected["development_100"]
    heldout = selected["heldout_300"]
    development_path = output_dir / "development_100.jsonl"
    heldout_inputs_path = output_dir / "heldout_300_inputs.jsonl"
    heldout_labels_path = output_dir / "heldout_300_labels.jsonl"
    write_jsonl(development_path, development)
    write_jsonl(heldout_inputs_path, (blind_record(row) for row in heldout))
    write_jsonl(heldout_labels_path, (label_record(row) for row in heldout))

    all_prepared_ids = {
        row["id"]
        for records in records_by_task.values()
        for row in records
    }
    selected_ids = {
        row["id"]
        for records in selected.values()
        for row in records
    }
    source_manifest_path = prepared_dir / "source_manifest.json"
    manifest = {
        "protocol": "stepguard_bigbench_mistake_nonmath_transfer",
        "protocol_version": PROTOCOL_VERSION,
        "dataset": DATASET_NAME,
        "dataset_repository": DATASET_REPOSITORY,
        "dataset_revision": PINNED_REVISION,
        "license": LICENSE,
        "selection_seed": seed,
        "tasks": list(SOURCE_TASKS),
        "annotation_regime": "human",
        "source_manifest_path": str(source_manifest_path),
        "source_manifest_sha256": _sha256(source_manifest_path),
        "primary_detector": {
            "selection_source": "ProcessBench GSM8K development 100",
            "risk_formula": "verifier_only",
            "risk_threshold": 0.05,
            "bbm_recalibration_before_primary_evaluation": False,
        },
        "development_policy": {
            "records": len(development),
            "allowed_uses": [
                "prompt-format debugging",
                "output-budget sensitivity analysis",
                "secondary verifier-model comparison",
            ],
            "prohibited_use": (
                "retuning the primary zero-shot detector reported on held-out"
            ),
        },
        "heldout_policy": {
            "records": len(heldout),
            "gold_fields_removed_from_inputs": sorted(GOLD_FIELDS),
            "configuration_must_be_frozen_before_unblinding": True,
            "per_task_results_required": True,
            "macro_average_required": True,
            "pooled_results_secondary": True,
        },
        "partitions": {
            "development_100": {
                **_partition_summary("development_100", development),
                "blinded": False,
                "path": str(development_path),
                "sha256": _sha256(development_path),
            },
            "heldout_300": {
                **_partition_summary("heldout_300", heldout),
                "blinded": True,
                "input_path": str(heldout_inputs_path),
                "input_sha256": _sha256(heldout_inputs_path),
                "labels_path": str(heldout_labels_path),
                "labels_sha256": _sha256(heldout_labels_path),
            },
            "reserve_500": {
                "records": len(all_prepared_ids - selected_ids),
                "materialized": False,
                "purpose": "untouched reserve for future confirmatory work",
            },
        },
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


def _prepare(args: argparse.Namespace) -> None:
    manifest = prepare_dataset(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps(manifest, indent=2))


def _freeze(args: argparse.Namespace) -> None:
    manifest = freeze_protocol(
        prepared_dir=args.prepared_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print(json.dumps(manifest, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline BIG-Bench Mistake preparation and protocol freezing",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--source-dir", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.set_defaults(handler=_prepare)

    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--prepared-dir", type=Path, required=True)
    freeze.add_argument("--output-dir", type=Path, required=True)
    freeze.add_argument("--seed", type=int, default=DEFAULT_SEED)
    freeze.add_argument("--overwrite", action="store_true")
    freeze.set_defaults(handler=_freeze)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
