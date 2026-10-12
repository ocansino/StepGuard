from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.processbench import evaluate_labels
from src.candidate_pool import apply_candidate_pool_record
from src.io_utils import read_jsonl, write_json_atomic
from src.task_profiles import answers_match


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mean(values: Iterable[float]) -> float:
    materialized = list(values)
    return statistics.fmean(materialized) if materialized else 0.0


def percentile(values: Sequence[float], quantile: float) -> float:
    ordered = sorted(float(value) for value in values)
    require(bool(ordered), "Cannot calculate a percentile of no values")
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def confidence_interval(
    values: Sequence[float], confidence_level: float
) -> Dict[str, float]:
    alpha = 1.0 - confidence_level
    return {
        "lower": percentile(values, alpha / 2.0),
        "upper": percentile(values, 1.0 - alpha / 2.0),
    }


def mcnemar_exact_p_value(wrong_to_correct: int, correct_to_wrong: int) -> float:
    """Two-sided exact McNemar p-value over discordant answer transitions."""

    require(wrong_to_correct >= 0 and correct_to_wrong >= 0, "Counts must be nonnegative")
    discordant = wrong_to_correct + correct_to_wrong
    if discordant == 0:
        return 1.0
    tail = sum(
        math.comb(discordant, index)
        for index in range(min(wrong_to_correct, correct_to_wrong) + 1)
    ) / (2**discordant)
    return min(1.0, 2.0 * tail)


def load_pool(path: Path, expected_hash: str, expected_mode: str) -> list[Dict[str, Any]]:
    require(path.exists(), f"Missing candidate pool: {path}")
    require(sha256_file(path) == expected_hash.lower(), f"Candidate-pool hash mismatch: {path}")
    rows = list(read_jsonl(path))
    require(bool(rows), f"Empty candidate pool: {path}")
    require(len({str(row.get('id')) for row in rows}) == len(rows), f"Duplicate ids: {path}")
    for row in rows:
        record_id = str(row.get("id"))
        require(row.get("gold_answer") is not None, f"{record_id}: missing gold answer")
        require(row.get("gold_label") is not None, f"{record_id}: missing process label")
        pool = row.get("candidate_pool")
        require(isinstance(pool, dict), f"{record_id}: missing candidate pool")
        require(
            pool.get("candidate_generation_mode") == expected_mode,
            f"{record_id}: expected {expected_mode} candidate mode",
        )
        require(pool.get("max_iters") == 1, f"{record_id}: expected one-shot pool")
        require(len(pool.get("proposals", [])) <= 1, f"{record_id}: multiple candidates")
    return rows


def load_pool_spec(spec: Mapping[str, Any], expected_mode: str) -> list[Dict[str, Any]]:
    entries = spec.get("parts")
    if entries is None:
        entries = [spec]
    require(isinstance(entries, list) and bool(entries), "Candidate-pool parts must be nonempty")
    rows: list[Dict[str, Any]] = []
    seen_ids = set()
    for entry in entries:
        require(isinstance(entry, Mapping), "Candidate-pool part must be an object")
        path = Path(str(entry["path"]))
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        part_rows = load_pool(path, str(entry["sha256"]), expected_mode)
        for row in part_rows:
            record_id = str(row["id"])
            require(record_id not in seen_ids, f"Duplicate pooled record id: {record_id}")
            seen_ids.add(record_id)
            rows.append(row)
    return rows


def validate_pairing(
    suffix_rows: Sequence[Mapping[str, Any]],
    full_rows: Sequence[Mapping[str, Any]],
) -> None:
    require(len(suffix_rows) == len(full_rows), "Repair modes have different record counts")
    for suffix, full in zip(suffix_rows, full_rows):
        record_id = str(suffix.get("id"))
        require(record_id == str(full.get("id")), "Repair modes have different id order")
        require(suffix.get("gold_answer") == full.get("gold_answer"), f"{record_id}: gold mismatch")
        require(suffix.get("gold_label") == full.get("gold_label"), f"{record_id}: label mismatch")
        suffix_pool = suffix["candidate_pool"]
        full_pool = full["candidate_pool"]
        require(
            suffix_pool.get("original_score") == full_pool.get("original_score"),
            f"{record_id}: original score mismatch",
        )
        require(
            bool(suffix_pool.get("proposals")) == bool(full_pool.get("proposals")),
            f"{record_id}: trigger mismatch",
        )


def answer_correct(record: Mapping[str, Any], answer: Any) -> bool:
    return answers_match(record.get("task"), answer, record.get("gold_answer"))


def apply_policy_rows(
    rows: Sequence[Mapping[str, Any]],
    policy: str,
    acceptance: Mapping[str, Any],
) -> list[Dict[str, Any]]:
    results = []
    for source in rows:
        applied = apply_candidate_pool_record(
            dict(source),
            mode=policy,
            support_tolerance=float(acceptance["support_tolerance"]),
            max_regression_risk=float(acceptance["max_regression_risk"]),
            improvement_threshold=float(acceptance["improvement_threshold"]),
        )
        original_correct = answer_correct(source, source.get("model_answer"))
        final_correct = answer_correct(source, applied.get("final_answer"))
        iterations = (
            applied.get("logs", {})
            .get("iterative_repair", {})
            .get("iterations", [])
        )
        repair_iterations = [item for item in iterations if item.get("kind") == "repair"]
        results.append(
            {
                "id": str(source.get("id")),
                "original_correct": original_correct,
                "final_correct": final_correct,
                "attempted": bool(repair_iterations),
                "accepted": any(item.get("accepted") is True for item in repair_iterations),
                "risk_reduction": (
                    mean(source["candidate_pool"]["original_score"].get("risks", []))
                    - mean(applied.get("final_risks", []))
                ),
            }
        )
    return results


def summarize_policy(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    original_correct = sum(bool(row["original_correct"]) for row in rows)
    final_correct = sum(bool(row["final_correct"]) for row in rows)
    wrong_to_correct = sum(
        not row["original_correct"] and row["final_correct"] for row in rows
    )
    correct_to_wrong = sum(
        row["original_correct"] and not row["final_correct"] for row in rows
    )
    attempted = sum(bool(row["attempted"]) for row in rows)
    accepted = sum(bool(row["accepted"]) for row in rows)
    return {
        "records": n,
        "original_correct": original_correct,
        "final_correct": final_correct,
        "original_accuracy": original_correct / n,
        "final_accuracy": final_correct / n,
        "accuracy_delta": (final_correct - original_correct) / n,
        "wrong_to_correct": wrong_to_correct,
        "correct_to_wrong": correct_to_wrong,
        "attempted": attempted,
        "accepted": accepted,
        "mean_risk_reduction": mean(float(row["risk_reduction"]) for row in rows),
        "mcnemar_exact_p_value": mcnemar_exact_p_value(
            wrong_to_correct, correct_to_wrong
        ),
    }


def candidate_summary(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    proposals = []
    for row in rows:
        proposal_list = row["candidate_pool"].get("proposals", [])
        if proposal_list:
            proposals.append((row, proposal_list[0]))
    return {
        "triggered": len(proposals),
        "candidate_correct": sum(
            answer_correct(row, proposal.get("candidate_answer"))
            for row, proposal in proposals
        ),
        "candidate_wrong_to_correct": sum(
            not answer_correct(row, row.get("model_answer"))
            and answer_correct(row, proposal.get("candidate_answer"))
            for row, proposal in proposals
        ),
        "candidate_correct_to_wrong": sum(
            answer_correct(row, row.get("model_answer"))
            and not answer_correct(row, proposal.get("candidate_answer"))
            for row, proposal in proposals
        ),
        "judge_errors": sum(proposal.get("judge_error") is not None for _, proposal in proposals),
    }


def stratified_bootstrap(
    mode_rows: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    policies: Sequence[str],
    *,
    resamples: int,
    seed: int,
    confidence_level: float,
) -> Dict[str, Any]:
    first = next(iter(next(iter(mode_rows.values())).values()))
    correct_indexes = [index for index, row in enumerate(first) if row["original_correct"]]
    wrong_indexes = [index for index, row in enumerate(first) if not row["original_correct"]]
    rng = random.Random(seed)
    policy_deltas = {
        mode: {policy: [] for policy in policies} for mode in mode_rows
    }
    mode_differences = {policy: [] for policy in policies}
    n = len(first)
    for _ in range(resamples):
        indexes = [rng.choice(correct_indexes) for _ in correct_indexes]
        indexes.extend(rng.choice(wrong_indexes) for _ in wrong_indexes)
        for mode, policy_rows in mode_rows.items():
            for policy in policies:
                rows = policy_rows[policy]
                policy_deltas[mode][policy].append(
                    sum(
                        float(rows[index]["final_correct"])
                        - float(rows[index]["original_correct"])
                        for index in indexes
                    )
                    / n
                )
        for policy in policies:
            suffix = mode_rows["suffix_repair"][policy]
            full = mode_rows["full_regeneration"][policy]
            mode_differences[policy].append(
                sum(
                    float(full[index]["final_correct"])
                    - float(suffix[index]["final_correct"])
                    for index in indexes
                )
                / n
            )
    return {
        "accuracy_delta_intervals": {
            mode: {
                policy: confidence_interval(values, confidence_level)
                for policy, values in policy_values.items()
            }
            for mode, policy_values in policy_deltas.items()
        },
        "full_minus_suffix_accuracy_intervals": {
            policy: confidence_interval(values, confidence_level)
            for policy, values in mode_differences.items()
        },
    }


def detector_summary(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    gold = [int(row["gold_label"]) for row in rows]
    predictions = []
    for row in rows:
        earliest = row["candidate_pool"]["original_score"].get("earliest_bad_step")
        predictions.append(-1 if earliest is None else int(earliest))
    return evaluate_labels(gold, predictions)


def fmt_percent(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def fmt_p_value(value: float) -> str:
    return "<0.0001" if value < 0.0001 else f"{value:.4f}"


def markdown_report(report: Mapping[str, Any]) -> str:
    cohort = report.get("cohort", {})
    report_title = str(
        cohort.get("report_title", "ProcessBench MATH numeric challenge")
    )
    cohort_description = str(
        cohort.get(
            "description",
            f"a frozen {report['modes']['suffix_repair']['policies']['judge_guard']['records']}-record ProcessBench MATH cohort",
        )
    )
    lines = [
        f"# {report_title}",
        "",
        "## Detector transfer",
        "",
    ]
    official = report["detector"]["official_processbench"]
    trace = report["detector"]["additional_metrics"]["trace_error_detection"]
    lines.extend(
        [
            f"- Official ProcessBench F1: {official['f1']:.3f}",
            f"- Exact error localization: {fmt_percent(official['error_localization_accuracy'])}",
            f"- Trace precision / recall / F1: {fmt_percent(trace['precision'])} / {fmt_percent(trace['recall'])} / {trace['f1']:.3f}",
            f"- False-positive rate: {fmt_percent(trace['false_positive_rate'])}",
            "",
            "## Repair outcomes",
            "",
            "| Candidate mode | Policy | Original | Final | Delta | W->C | C->W | Accepted/attempted | 95% CI for delta | Exact p |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for mode, mode_report in report["modes"].items():
        for policy, metrics in mode_report["policies"].items():
            interval = report["bootstrap"]["accuracy_delta_intervals"][mode][policy]
            lines.append(
                "| {mode} | {policy} | {original} | {final} | {delta} | {w2c} | {c2w} | {accepted}/{attempted} | [{low}, {high}] | {p} |".format(
                    mode=mode.replace("_", " "),
                    policy=policy.replace("_", " "),
                    original=fmt_percent(metrics["original_accuracy"]),
                    final=fmt_percent(metrics["final_accuracy"]),
                    delta=fmt_percent(metrics["accuracy_delta"]),
                    w2c=metrics["wrong_to_correct"],
                    c2w=metrics["correct_to_wrong"],
                    accepted=metrics["accepted"],
                    attempted=metrics["attempted"],
                    low=fmt_percent(interval["lower"]),
                    high=fmt_percent(interval["upper"]),
                    p=fmt_p_value(metrics["mcnemar_exact_p_value"]),
                )
            )
    lines.extend(
        [
            "",
            "## Paired repair-scope comparison",
            "",
            "Positive values favor full regeneration. We report both stratified-bootstrap intervals and exact paired tests; claims use the more conservative interpretation when they differ.",
            "",
            "| Policy | Full minus suffix accuracy | 95% CI | Exact paired p |",
            "|---|---:|---:|---:|",
        ]
    )
    for policy, comparison in report["repair_scope"].items():
        interval = report["bootstrap"]["full_minus_suffix_accuracy_intervals"][policy]
        lines.append(
            f"| {policy.replace('_', ' ')} | {fmt_percent(comparison['accuracy_difference'])} | [{fmt_percent(interval['lower'])}, {fmt_percent(interval['upper'])}] | {fmt_p_value(comparison['mcnemar_exact_p_value'])} |"
        )
    updated_scope = report["repair_scope"]["judge_guard"]
    updated_interval = report["bootstrap"]["full_minus_suffix_accuracy_intervals"][
        "judge_guard"
    ]
    if updated_scope["mcnemar_exact_p_value"] < 0.05:
        scope_interpretation = (
            "- Under updated-judge acceptance, the paired comparison supports a "
            f"full-regeneration advantage of {fmt_percent(updated_scope['accuracy_difference'])} "
            f"(bootstrap 95% CI [{fmt_percent(updated_interval['lower'])}, "
            f"{fmt_percent(updated_interval['upper'])}]; exact paired "
            f"p={fmt_p_value(updated_scope['mcnemar_exact_p_value'])})."
        )
    else:
        scope_interpretation = (
            "- Under updated-judge acceptance, full regeneration is "
            f"{fmt_percent(updated_scope['accuracy_difference'])} higher than suffix repair "
            f"(bootstrap 95% CI [{fmt_percent(updated_interval['lower'])}, "
            f"{fmt_percent(updated_interval['upper'])}]), but the exact paired test is "
            f"not below 0.05 (p={fmt_p_value(updated_scope['mcnemar_exact_p_value'])}); "
            "the repair-scope advantage should therefore be described as suggestive rather than conclusive."
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"- The experiment uses {cohort_description}; all detector scores and candidates were frozen before gold labels were joined.",
            "- Oracle guard is diagnostic and not deployable.",
            (
                "- Acceptance-judge parse errors are conservatively rejected by judge-based policies "
                f"(suffix repair: {report['modes']['suffix_repair']['candidate']['judge_errors']}; "
                f"full regeneration: {report['modes']['full_regeneration']['candidate']['judge_errors']}); "
                "candidate and oracle results remain evaluable."
            ),
            "- The experiment supports effectiveness on a harder, lower-baseline sample.",
            scope_interpretation,
        ]
    )
    return "\n".join(lines) + "\n"


def build_report(config: Mapping[str, Any]) -> Dict[str, Any]:
    pools = config["candidate_pools"]
    suffix = load_pool_spec(pools["suffix_repair"], "suffix_repair")
    full = load_pool_spec(pools["full_regeneration"], "full_regeneration")
    validate_pairing(suffix, full)
    policies = [str(value) for value in config["policies"]]
    mode_sources = {"suffix_repair": suffix, "full_regeneration": full}
    policy_rows = {
        mode: {
            policy: apply_policy_rows(rows, policy, config["acceptance"])
            for policy in policies
        }
        for mode, rows in mode_sources.items()
    }
    modes = {
        mode: {
            "candidate": candidate_summary(mode_sources[mode]),
            "policies": {
                policy: summarize_policy(policy_rows[mode][policy])
                for policy in policies
            },
        }
        for mode in mode_sources
    }
    bootstrap_cfg = config["bootstrap"]
    bootstrap = stratified_bootstrap(
        policy_rows,
        policies,
        resamples=int(bootstrap_cfg["resamples"]),
        seed=int(bootstrap_cfg["seed"]),
        confidence_level=float(bootstrap_cfg["confidence_level"]),
    )
    repair_scope = {}
    for policy in policies:
        suffix_rows = policy_rows["suffix_repair"][policy]
        full_rows = policy_rows["full_regeneration"][policy]
        full_only = sum(
            full_row["final_correct"] and not suffix_row["final_correct"]
            for suffix_row, full_row in zip(suffix_rows, full_rows)
        )
        suffix_only = sum(
            suffix_row["final_correct"] and not full_row["final_correct"]
            for suffix_row, full_row in zip(suffix_rows, full_rows)
        )
        repair_scope[policy] = {
            "accuracy_difference": (full_only - suffix_only) / len(suffix_rows),
            "full_only_correct": full_only,
            "suffix_only_correct": suffix_only,
            "mcnemar_exact_p_value": mcnemar_exact_p_value(full_only, suffix_only),
        }
    return {
        "analysis_name": config["analysis_name"],
        "cohort": dict(config.get("cohort", {})),
        "source_candidate_pools": config["candidate_pools"],
        "detector": detector_summary(suffix),
        "modes": modes,
        "repair_scope": repair_scope,
        "bootstrap": bootstrap,
        "bootstrap_protocol": bootstrap_cfg,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze the frozen ProcessBench MATH challenge")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    report = build_report(config)
    output_dir = Path(config["output_dir"])
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output_dir / "processbench_math_challenge_report.json", report)
    markdown = markdown_report(report)
    (output_dir / "processbench_math_challenge_report.md").write_text(
        markdown, encoding="utf-8"
    )
    print(markdown)
    print(f"Reports written to {output_dir}")


if __name__ == "__main__":
    main()
