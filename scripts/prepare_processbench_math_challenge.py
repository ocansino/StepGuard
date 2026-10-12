from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.io_utils import read_jsonl, write_json_atomic, write_jsonl
from src.task_profiles import answers_match


MATH_REPOSITORY = "EleutherAI/hendrycks_math"
MATH_REVISION = "7811dc4cf37bd3a0384adc84f33da0695629b4dc"
CHALLENGE_VERSION = 1
DEFAULT_SEED = 20261010
DEFAULT_RECORDS = 100
DEFAULT_ARTIFACT_PREFIX = "math_numeric_challenge_100"
PLAIN_NUMBER_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)")
FINAL_ANSWER_RE = re.compile(r"final\s+answer\s*:\s*(.*)", re.IGNORECASE)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_key(record_id: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{record_id}".encode("utf-8")).hexdigest()


def normalize_problem(text: str) -> str:
    return " ".join(str(text).split())


def extract_boxed_expressions(text: str) -> List[str]:
    """Return balanced-brace contents for every LaTeX ``\\boxed{...}``."""

    value = str(text or "")
    token = "\\boxed"
    results: List[str] = []
    start = 0

    while True:
        token_index = value.find(token, start)
        if token_index < 0:
            break

        opening = token_index + len(token)
        while opening < len(value) and value[opening].isspace():
            opening += 1
        if opening >= len(value) or value[opening] != "{":
            start = opening
            continue

        depth = 0
        for index in range(opening, len(value)):
            character = value[index]
            if character == "{":
                depth += 1
            elif character == "}":
                depth -= 1
                if depth == 0:
                    results.append(value[opening + 1 : index])
                    start = index + 1
                    break
        else:
            break

    return results


def extract_reference_answer(solution: str) -> str:
    boxed = extract_boxed_expressions(solution)
    _require(bool(boxed), "MATH reference solution has no boxed answer")
    return boxed[-1].strip().replace(",", "")


def extract_original_answer(trace: str) -> str | None:
    boxed = extract_boxed_expressions(trace)
    if boxed:
        return boxed[-1].strip()

    matches = list(FINAL_ANSWER_RE.finditer(str(trace or "")))
    if not matches:
        return None
    return matches[-1].group(1).strip()


def load_math_references(parquet_root: Path) -> Dict[str, Dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as error:  # pragma: no cover - environment guard
        raise RuntimeError("pyarrow is required to read the pinned MATH snapshot") from error

    paths = sorted(parquet_root.glob("*/test-*.parquet"))
    _require(bool(paths), f"No MATH test parquet files found under {parquet_root}")

    references: Dict[str, Dict[str, Any]] = {}
    for path in paths:
        subject = path.parent.name
        for source_index, row in enumerate(pq.read_table(path).to_pylist()):
            problem = str(row.get("problem", ""))
            key = normalize_problem(problem)
            _require(bool(key), f"{path}: MATH record {source_index} has no problem")
            _require(key not in references, f"Duplicate normalized MATH problem: {problem}")
            solution = str(row.get("solution", ""))
            references[key] = {
                "problem": problem,
                "solution": solution,
                "gold_answer": extract_reference_answer(solution),
                "level": row.get("level"),
                "type": row.get("type"),
                "subject": subject,
                "source_index": source_index,
                "source_path": str(path),
            }
    return references


def _challenge_input(
    record: Mapping[str, Any],
    reference: Mapping[str, Any],
    model_answer: str,
) -> Dict[str, Any]:
    return {
        "id": record["id"],
        "task": "math",
        "source": "processbench/math_numeric_challenge_v1",
        "question": record["question"],
        "model_trace": record["model_trace"],
        "model_answer": model_answer,
        "benchmark_steps": list(record["benchmark_steps"]),
        "generator": record.get("generator"),
        "benchmark": dict(record.get("benchmark", {})),
        "math_reference": {
            "repository": MATH_REPOSITORY,
            "revision": MATH_REVISION,
            "split": "test",
            "subject": reference["subject"],
            "source_index": reference["source_index"],
            "level": reference.get("level"),
            "type": reference.get("type"),
            "answer_contract": "plain_numeric_v1",
        },
    }


def _challenge_gold(
    record: Mapping[str, Any],
    reference: Mapping[str, Any],
) -> Dict[str, Any]:
    return {
        "id": record["id"],
        "gold_answer": reference["gold_answer"],
        "gold_label": record["gold_label"],
        "gold_earliest_bad_step": record["gold_earliest_bad_step"],
        "final_answer_correct": record["final_answer_correct"],
    }


def build_eligible_records(
    processbench_records: Sequence[Mapping[str, Any]],
    math_references: Mapping[str, Mapping[str, Any]],
) -> Tuple[List[Tuple[Dict[str, Any], Dict[str, Any]]], Dict[str, int]]:
    eligible: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    excluded: Counter[str] = Counter()

    for record in processbench_records:
        reference = math_references.get(normalize_problem(str(record["question"])))
        if reference is None:
            excluded["unmatched_question"] += 1
            continue

        gold_answer = str(reference["gold_answer"])
        if not PLAIN_NUMBER_RE.fullmatch(gold_answer):
            excluded["non_plain_numeric_gold"] += 1
            continue

        model_answer = extract_original_answer(str(record["model_trace"]))
        if model_answer is None:
            excluded["missing_original_answer"] += 1
            continue

        score_correct = answers_match("math", model_answer, gold_answer)
        if score_correct != bool(record["final_answer_correct"]):
            excluded["normalizer_disagrees_with_processbench"] += 1
            continue

        eligible.append(
            (
                _challenge_input(record, reference, model_answer),
                _challenge_gold(record, reference),
            )
        )

    return eligible, dict(sorted(excluded.items()))


def freeze_challenge(
    *,
    processbench_path: Path,
    math_parquet_root: Path,
    output_dir: Path,
    seed: int = DEFAULT_SEED,
    records: int = DEFAULT_RECORDS,
    selection_offset: int = 0,
    artifact_prefix: str = DEFAULT_ARTIFACT_PREFIX,
    cohort_role: str = "pilot",
    overwrite: bool = False,
) -> Dict[str, Any]:
    _require(records > 0, "records must be positive")
    _require(selection_offset >= 0, "selection_offset must be nonnegative")
    _require(bool(artifact_prefix.strip()), "artifact_prefix must not be empty")
    _require(
        Path(artifact_prefix).name == artifact_prefix,
        "artifact_prefix must be a filename prefix, not a path",
    )
    inputs_path = output_dir / f"{artifact_prefix}_inputs.jsonl"
    gold_path = output_dir / f"{artifact_prefix}_gold.jsonl"
    manifest_path = output_dir / f"{artifact_prefix}_manifest.json"
    for path in (inputs_path, gold_path, manifest_path):
        if path.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite frozen challenge artifact: {path}")

    processbench_records = list(read_jsonl(processbench_path))
    _require(bool(processbench_records), "ProcessBench MATH source is empty")
    math_references = load_math_references(math_parquet_root)
    eligible, excluded = build_eligible_records(processbench_records, math_references)
    _require(
        len(eligible) >= selection_offset + records,
        (
            f"Only {len(eligible)} score-compatible records are available for "
            f"offset {selection_offset} and count {records}"
        ),
    )

    ranked = sorted(
        eligible,
        key=lambda pair: _stable_key(str(pair[0]["id"]), seed),
    )
    selected = ranked[selection_offset : selection_offset + records]
    selected_inputs = [pair[0] for pair in selected]
    selected_gold = [pair[1] for pair in selected]

    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(inputs_path, selected_inputs)
    write_jsonl(gold_path, selected_gold)

    parquet_sources = sorted(math_parquet_root.glob("*/test-*.parquet"))
    manifest = {
        "protocol": "stepguard_processbench_math_numeric_challenge",
        "protocol_version": CHALLENGE_VERSION,
        "purpose": "frozen_harder_math_detection_and_one_shot_repair_stress_test",
        "cohort_role": cohort_role,
        "selection_seed": seed,
        "selection_offset": selection_offset,
        "selection_rank_start": selection_offset + 1,
        "selection_rank_end": selection_offset + records,
        "selection": (
            "filter to exact ProcessBench-to-MATH question matches with plain-numeric "
            "gold answers and an existing-normalizer result consistent with the stored "
            "ProcessBench final-answer-correctness label; rank all eligible records by "
            "sha256(seed:id), then take the configured contiguous rank interval without "
            "outcome stratification"
        ),
        "records": records,
        "eligible_records": len(eligible),
        "eligible_ranking_sha256": hashlib.sha256(
            "\n".join(str(pair[0]["id"]) for pair in ranked).encode("utf-8")
        ).hexdigest(),
        "eligible_records_remaining_after_cohort": (
            len(eligible) - selection_offset - records
        ),
        "excluded_records": excluded,
        "processbench_source": {
            "path": str(processbench_path),
            "sha256": _sha256(processbench_path),
            "records": len(processbench_records),
        },
        "math_source": {
            "repository": MATH_REPOSITORY,
            "revision": MATH_REVISION,
            "split": "test",
            "records": len(math_references),
            "parquet_files": [
                {
                    "path": str(path),
                    "sha256": _sha256(path),
                }
                for path in parquet_sources
            ],
        },
        "blinding": {
            "candidate_generation_input_omits": [
                "gold_answer",
                "gold_label",
                "gold_earliest_bad_step",
                "final_answer_correct",
            ],
            "gold_join_performed_after_candidate_freeze": True,
        },
        "detector": {
            "selection_source": "processbench_gsm8k_development_100",
            "risk_formula": "verifier_only",
            "risk_threshold": 0.05,
            "math_recalibration": False,
        },
        "candidate_protocol": {
            "candidates_per_trigger": 1,
            "modes": ["suffix_repair", "full_regeneration"],
            "acceptance_policies": ["risk_only", "judge_guard", "oracle_guard"],
        },
        "inputs_path": str(inputs_path),
        "inputs_sha256": _sha256(inputs_path),
        "gold_path": str(gold_path),
        "gold_sha256": _sha256(gold_path),
        "record_ids": [row["id"] for row in selected_inputs],
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


def join_gold(
    *,
    candidate_pool_path: Path,
    gold_path: Path,
    output_path: Path,
    overwrite: bool = False,
) -> int:
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite unblinded candidate pool: {output_path}")

    records = list(read_jsonl(candidate_pool_path))
    gold_rows = list(read_jsonl(gold_path))
    gold_by_id = {str(row["id"]): dict(row) for row in gold_rows}
    _require(len(gold_by_id) == len(gold_rows), "Gold file contains duplicate ids")
    _require(
        {str(record["id"]) for record in records} == set(gold_by_id),
        "Candidate-pool ids do not match the frozen gold ids",
    )

    unblinded = []
    for record in records:
        gold = gold_by_id[str(record["id"])]
        _require(
            answers_match("math", record.get("model_answer"), gold["gold_answer"])
            == bool(gold["final_answer_correct"]),
            f"{record['id']}: original answer no longer matches the frozen label",
        )
        merged = dict(record)
        merged.update(gold)
        unblinded.append(merged)

    write_jsonl(output_path, unblinded)
    return len(unblinded)


def attach_frozen_detector_scores(
    *,
    inputs_path: Path,
    predictions_path: Path,
    output_path: Path,
    overwrite: bool = False,
) -> int:
    """Attach strict blind ProcessBench scores for policy-neutral candidate generation."""

    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite scored challenge input: {output_path}")

    input_rows = list(read_jsonl(inputs_path))
    prediction_rows = list(read_jsonl(predictions_path))
    _require(
        len(input_rows) == len(prediction_rows),
        "Challenge input and detector prediction counts differ",
    )

    scored = []
    for index, (record, prediction) in enumerate(zip(input_rows, prediction_rows)):
        _require(
            record.get("id") == prediction.get("id"),
            f"Detector prediction id/order mismatch at index {index}",
        )
        _require(
            not {"gold_answer", "gold_label", "final_answer_correct"}.intersection(
                prediction
            ),
            f"{record['id']}: blind detector prediction contains gold fields",
        )
        score = prediction.get("stepguard_score")
        _require(isinstance(score, Mapping), f"{record['id']}: missing detector score")
        _require(
            score.get("steps") == record.get("benchmark_steps"),
            f"{record['id']}: frozen score steps differ from benchmark steps",
        )
        detector_identity = prediction.get("detector_identity")
        _require(
            isinstance(detector_identity, Mapping),
            f"{record['id']}: missing detector identity",
        )

        merged = dict(record)
        merged["candidate_pool"] = {
            "construction_policy": "strict_processbench_score_source",
            "candidate_generation_mode": None,
            "original_score_source": "processbench_strict_blind_prediction",
            "risk_threshold": detector_identity.get("risk_threshold"),
            "scoring": dict(detector_identity.get("scoring") or {}),
            "improvement_threshold": 0.02,
            "max_iters": 0,
            "original_score": dict(score),
            "proposals": [],
            "generation_stop_reason": "score_source_only",
            "generation_errors": [],
        }
        scored.append(merged)

    write_jsonl(output_path, scored)
    return len(scored)


def write_untriggered_generation_inputs(
    *,
    scored_inputs_path: Path,
    output_path: Path,
    expected_records: int | None = None,
    overwrite: bool = False,
) -> int:
    """Freeze the detector-negative records for unconditional-baseline completion."""

    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite unconditional-baseline input: {output_path}"
        )

    gold_fields = {
        "gold_answer",
        "gold_label",
        "gold_earliest_bad_step",
        "final_answer_correct",
    }
    selected = []
    for record in read_jsonl(scored_inputs_path):
        record_id = str(record.get("id"))
        _require(
            not gold_fields.intersection(record),
            f"{record_id}: scored input contains gold fields",
        )
        pool = record.get("candidate_pool")
        _require(isinstance(pool, Mapping), f"{record_id}: missing candidate pool")
        score = pool.get("original_score")
        _require(isinstance(score, Mapping), f"{record_id}: missing original score")
        _require(
            not pool.get("proposals"),
            f"{record_id}: scored input already contains proposals",
        )
        if score.get("earliest_bad_step") is None:
            selected.append(dict(record))

    if expected_records is not None:
        _require(
            len(selected) == expected_records,
            f"Expected {expected_records} untriggered records, found {len(selected)}",
        )
    _require(bool(selected), "No untriggered records were selected")
    write_jsonl(output_path, selected)
    return len(selected)


def _prepare(args: argparse.Namespace) -> None:
    manifest = freeze_challenge(
        processbench_path=args.processbench,
        math_parquet_root=args.math_parquet_root,
        output_dir=args.output_dir,
        seed=args.seed,
        records=args.records,
        selection_offset=args.selection_offset,
        artifact_prefix=args.artifact_prefix,
        cohort_role=args.cohort_role,
        overwrite=args.overwrite,
    )
    print(json.dumps(manifest, indent=2))


def _join(args: argparse.Namespace) -> None:
    count = join_gold(
        candidate_pool_path=args.candidate_pool,
        gold_path=args.gold,
        output_path=args.output,
        overwrite=args.overwrite,
    )
    print(json.dumps({"records": count, "output": str(args.output)}, indent=2))


def _attach_scores(args: argparse.Namespace) -> None:
    count = attach_frozen_detector_scores(
        inputs_path=args.inputs,
        predictions_path=args.predictions,
        output_path=args.output,
        overwrite=args.overwrite,
    )
    print(json.dumps({"records": count, "output": str(args.output)}, indent=2))


def _select_untriggered(args: argparse.Namespace) -> None:
    count = write_untriggered_generation_inputs(
        scored_inputs_path=args.scored_inputs,
        output_path=args.output,
        expected_records=args.expected_records,
        overwrite=args.overwrite,
    )
    print(json.dumps({"records": count, "output": str(args.output)}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Freeze and unblind the ProcessBench MATH numeric challenge",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--processbench", type=Path, required=True)
    prepare.add_argument("--math-parquet-root", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--seed", type=int, default=DEFAULT_SEED)
    prepare.add_argument("--records", type=int, default=DEFAULT_RECORDS)
    prepare.add_argument("--selection-offset", type=int, default=0)
    prepare.add_argument(
        "--artifact-prefix",
        default=DEFAULT_ARTIFACT_PREFIX,
    )
    prepare.add_argument("--cohort-role", default="pilot")
    prepare.add_argument("--overwrite", action="store_true")
    prepare.set_defaults(handler=_prepare)

    join = subparsers.add_parser("join-gold")
    join.add_argument("--candidate-pool", type=Path, required=True)
    join.add_argument("--gold", type=Path, required=True)
    join.add_argument("--output", type=Path, required=True)
    join.add_argument("--overwrite", action="store_true")
    join.set_defaults(handler=_join)

    attach = subparsers.add_parser("attach-scores")
    attach.add_argument("--inputs", type=Path, required=True)
    attach.add_argument("--predictions", type=Path, required=True)
    attach.add_argument("--output", type=Path, required=True)
    attach.add_argument("--overwrite", action="store_true")
    attach.set_defaults(handler=_attach_scores)

    select_untriggered = subparsers.add_parser("select-untriggered")
    select_untriggered.add_argument("--scored-inputs", type=Path, required=True)
    select_untriggered.add_argument("--output", type=Path, required=True)
    select_untriggered.add_argument("--expected-records", type=int)
    select_untriggered.add_argument("--overwrite", action="store_true")
    select_untriggered.set_defaults(handler=_select_untriggered)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
