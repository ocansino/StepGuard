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

from src.io_utils import read_jsonl, write_json_atomic, write_jsonl
from src.parsing import split_steps
from src.task_profiles import answers_match


GOLD_FIELDS = {
    "gold_answer",
    "gold_label",
    "gold_earliest_bad_step",
    "final_answer_correct",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_unique_ids(rows: Sequence[Mapping[str, Any]], description: str) -> None:
    ids = [str(row.get("id")) for row in rows]
    require(len(ids) == len(set(ids)), f"{description} contains duplicate ids")


def scored_record(base: Mapping[str, Any], score: Mapping[str, Any], source: str) -> Dict[str, Any]:
    require(
        list(score.get("steps", [])) == list(base.get("benchmark_steps", [])),
        f"{base.get('id')}: score steps differ from OpenAI trace steps",
    )
    merged = dict(base)
    merged["candidate_pool"] = {
        "construction_policy": "openai_self_intervention_score_source",
        "candidate_generation_mode": None,
        "original_score_source": source,
        "risk_threshold": 0.05,
        "scoring": {
            "risk_threshold": 0.05,
            "risk_formula": "verifier_only",
        },
        "improvement_threshold": 0.02,
        "max_iters": 0,
        "original_score": dict(score),
        "proposals": [],
        "generation_stop_reason": "score_source_only",
        "generation_errors": [],
    }
    return merged


def prepare_openai_base(
    *,
    candidate_pool_path: Path,
    completion_path: Path,
    output_dir: Path,
    expected_records: int = 400,
    expected_reused_scores: int = 215,
    expected_completion: int = 185,
    model: str = "gpt-5.4-mini-2026-03-17",
    prompt_id: str = "cot_steps_v1",
    overwrite: bool = False,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    base_path = output_dir / "openai_base_400_inputs.jsonl"
    reused_path = output_dir / "openai_base_215_reused_scored.jsonl"
    unscored_path = output_dir / "openai_base_185_unscored_inputs.jsonl"
    manifest_path = output_dir / "openai_base_400_manifest.json"
    for path in (base_path, reused_path, unscored_path, manifest_path):
        if path.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite frozen artifact: {path}")

    source_rows = list(read_jsonl(candidate_pool_path))
    completion_rows = list(read_jsonl(completion_path))
    require(len(source_rows) == expected_records, "Unexpected candidate-pool record count")
    require(len(completion_rows) == expected_completion, "Unexpected completion count")
    require_unique_ids(source_rows, "Candidate pool")
    require_unique_ids(completion_rows, "Completion")
    require(
        all(not (GOLD_FIELDS & set(row)) for row in source_rows),
        "Candidate pool must remain gold-blind",
    )
    require(
        all(not (GOLD_FIELDS & set(row)) for row in completion_rows),
        "Completion must remain gold-blind",
    )
    completion_by_id = {str(row["id"]): row for row in completion_rows}

    base_rows = []
    reused_rows = []
    unscored_rows = []
    proposal_ids = set()
    for source in source_rows:
        record_id = str(source["id"])
        pool = source.get("candidate_pool")
        require(isinstance(pool, Mapping), f"{record_id}: missing candidate pool")
        proposals = pool.get("proposals", [])
        require(isinstance(proposals, list), f"{record_id}: invalid proposals")
        require(len(proposals) <= 1, f"{record_id}: expected at most one proposal")

        if proposals:
            proposal_ids.add(record_id)
            proposal = proposals[0]
            trace = str(proposal.get("candidate_trace", "")).strip()
            answer = str(proposal.get("candidate_answer", "")).strip()
            score = proposal.get("candidate_score")
            require(isinstance(score, Mapping), f"{record_id}: missing candidate score")
            steps = list(score.get("steps", []))
            provenance = "frozen_full_regeneration_candidate"
        else:
            require(record_id in completion_by_id, f"{record_id}: missing completion trace")
            completion = completion_by_id[record_id]
            require(completion.get("model") == model, f"{record_id}: completion model mismatch")
            require(
                completion.get("prompt_id") == prompt_id,
                f"{record_id}: completion prompt mismatch",
            )
            trace = str(completion.get("model_trace", "")).strip()
            answer = str(completion.get("model_answer", "")).strip()
            steps = split_steps(trace)
            score = None
            provenance = "unconditional_regeneration_completion"

        require(bool(trace), f"{record_id}: empty OpenAI trace")
        require(bool(answer), f"{record_id}: empty OpenAI answer")
        require(bool(steps), f"{record_id}: OpenAI trace has no parsed steps")
        base = {
            "id": record_id,
            "task": "math",
            "source": "processbench/math_numeric_openai_self_intervention_v1",
            "question": source["question"],
            "model_trace": trace,
            "model_answer": answer,
            "benchmark_steps": steps,
            "generator": model,
            "benchmark": dict(source.get("benchmark", {})),
            "math_reference": dict(source.get("math_reference", {})),
            "openai_base_provenance": {
                "source": provenance,
                "model": model,
                "prompt_id": prompt_id,
                "temperature": 0.2,
                "max_output_tokens": 1600,
            },
        }
        base_rows.append(base)
        if score is None:
            unscored_rows.append(base)
        else:
            reused_rows.append(
                scored_record(base, score, "reused_frozen_candidate_score")
            )

    require(len(reused_rows) == expected_reused_scores, "Unexpected reused-score count")
    require(len(unscored_rows) == expected_completion, "Unexpected unscored count")
    require(set(completion_by_id) == {str(row["id"]) for row in unscored_rows}, "Completion ids are not exactly the unscored complement")
    require(len(proposal_ids) + len(completion_by_id) == expected_records, "Incomplete OpenAI base coverage")

    write_jsonl(base_path, base_rows)
    write_jsonl(reused_path, reused_rows)
    write_jsonl(unscored_path, unscored_rows)
    manifest = {
        "protocol": "processbench_math_openai_self_intervention",
        "protocol_version": 1,
        "role": "exploratory_homogeneous_openai_generation_verification_repair",
        "records": len(base_rows),
        "reused_scored_records": len(reused_rows),
        "unscored_records": len(unscored_rows),
        "process_labels_applicable": False,
        "final_answer_gold_applicable": True,
        "generation_contract": {
            "model": model,
            "prompt_id": prompt_id,
            "temperature": 0.2,
            "max_output_tokens": 1600,
        },
        "source_candidate_pool": {
            "path": str(candidate_pool_path),
            "sha256": sha256_file(candidate_pool_path),
        },
        "source_completion": {
            "path": str(completion_path),
            "sha256": sha256_file(completion_path),
        },
        "artifacts": {
            "base_inputs": {"path": str(base_path), "sha256": sha256_file(base_path)},
            "reused_scored": {"path": str(reused_path), "sha256": sha256_file(reused_path)},
            "unscored_inputs": {"path": str(unscored_path), "sha256": sha256_file(unscored_path)},
        },
        "record_ids": [str(row["id"]) for row in base_rows],
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


def finalize_scores(
    *,
    base_path: Path,
    reused_scored_path: Path,
    predictions_path: Path,
    output_path: Path,
    expected_records: int = 400,
    overwrite: bool = False,
) -> int:
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite scored base: {output_path}")
    base_rows = list(read_jsonl(base_path))
    reused_rows = list(read_jsonl(reused_scored_path))
    predictions = list(read_jsonl(predictions_path))
    require(len(base_rows) == expected_records, "Unexpected base record count")
    require_unique_ids(base_rows, "OpenAI base")
    scored_by_id = {str(row["id"]): dict(row) for row in reused_rows}
    require(len(scored_by_id) == len(reused_rows), "Reused scores contain duplicate ids")

    base_by_id = {str(row["id"]): row for row in base_rows}
    for prediction in predictions:
        record_id = str(prediction.get("id"))
        require(record_id in base_by_id, f"Unexpected prediction id: {record_id}")
        require(record_id not in scored_by_id, f"Duplicate score source for {record_id}")
        require(
            not (GOLD_FIELDS & set(prediction)),
            f"{record_id}: blind prediction contains gold fields",
        )
        score = prediction.get("stepguard_score")
        require(isinstance(score, Mapping), f"{record_id}: missing prediction score")
        scored_by_id[record_id] = scored_record(
            base_by_id[record_id], score, "new_blind_detector_score"
        )

    require(set(scored_by_id) == set(base_by_id), "Scored records do not cover the complete base")
    ordered = [scored_by_id[str(row["id"])] for row in base_rows]
    write_jsonl(output_path, ordered)
    return len(ordered)


def join_gold_answers(
    *,
    candidate_pool_path: Path,
    gold_path: Path,
    output_path: Path,
    overwrite: bool = False,
) -> int:
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite unblinded pool: {output_path}")
    records = list(read_jsonl(candidate_pool_path))
    gold_rows = list(read_jsonl(gold_path))
    gold_by_id = {str(row["id"]): row.get("gold_answer") for row in gold_rows}
    require(len(gold_by_id) == len(gold_rows), "Gold file contains duplicate ids")
    require({str(row["id"]) for row in records} == set(gold_by_id), "Candidate and gold ids differ")
    joined = []
    for record in records:
        merged = dict(record)
        merged["gold_answer"] = gold_by_id[str(record["id"])]
        merged["base_answer_correct"] = answers_match(
            record.get("task"), record.get("model_answer"), merged["gold_answer"]
        )
        joined.append(merged)
    write_jsonl(output_path, joined)
    return len(joined)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare the OpenAI self-intervention MATH study")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--candidate-pool", type=Path, required=True)
    prepare.add_argument("--completion", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--expected-records", type=int, default=400)
    prepare.add_argument("--expected-reused-scores", type=int, default=215)
    prepare.add_argument("--expected-completion", type=int, default=185)
    prepare.add_argument("--overwrite", action="store_true")

    finalize = subparsers.add_parser("finalize-scores")
    finalize.add_argument("--base", type=Path, required=True)
    finalize.add_argument("--reused-scored", type=Path, required=True)
    finalize.add_argument("--predictions", type=Path, required=True)
    finalize.add_argument("--output", type=Path, required=True)
    finalize.add_argument("--expected-records", type=int, default=400)
    finalize.add_argument("--overwrite", action="store_true")

    join = subparsers.add_parser("join-gold-answers")
    join.add_argument("--candidate-pool", type=Path, required=True)
    join.add_argument("--gold", type=Path, required=True)
    join.add_argument("--output", type=Path, required=True)
    join.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "prepare":
        result = prepare_openai_base(
            candidate_pool_path=args.candidate_pool,
            completion_path=args.completion,
            output_dir=args.output_dir,
            expected_records=args.expected_records,
            expected_reused_scores=args.expected_reused_scores,
            expected_completion=args.expected_completion,
            overwrite=args.overwrite,
        )
        print(json.dumps(result, indent=2))
    elif args.command == "finalize-scores":
        count = finalize_scores(
            base_path=args.base,
            reused_scored_path=args.reused_scored,
            predictions_path=args.predictions,
            output_path=args.output,
            expected_records=args.expected_records,
            overwrite=args.overwrite,
        )
        print(json.dumps({"records": count, "output": str(args.output)}, indent=2))
    else:
        count = join_gold_answers(
            candidate_pool_path=args.candidate_pool,
            gold_path=args.gold,
            output_path=args.output,
            overwrite=args.overwrite,
        )
        print(json.dumps({"records": count, "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
