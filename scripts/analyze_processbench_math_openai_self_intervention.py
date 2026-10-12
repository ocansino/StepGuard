from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_processbench_math_challenge import (
    answer_correct,
    apply_policy_rows,
    confidence_interval,
    mcnemar_exact_p_value,
    require,
    sha256_file,
    summarize_policy,
)
from src.io_utils import read_jsonl, write_json_atomic


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def direct_policy_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    minimum_risk_improvement: float | None,
) -> list[Dict[str, Any]]:
    results = []
    for row in rows:
        proposals = row["candidate_pool"].get("proposals", [])
        proposal = proposals[0] if proposals else None
        accepted = proposal is not None and (
            minimum_risk_improvement is None
            or float(proposal["improvement"]) >= minimum_risk_improvement
        )
        original_correct = answer_correct(row, row.get("model_answer"))
        final_answer = (
            proposal.get("candidate_answer") if accepted else row.get("model_answer")
        )
        final_correct = answer_correct(row, final_answer)
        results.append(
            {
                "id": str(row["id"]),
                "original_correct": original_correct,
                "final_correct": final_correct,
                "attempted": proposal is not None,
                "accepted": accepted,
                "risk_reduction": (
                    float(proposal["improvement"]) if accepted else 0.0
                ),
            }
        )
    return results


def load_self_intervention_pool(
    path: Path, expected_hash: str
) -> list[Dict[str, Any]]:
    require(path.exists(), f"Missing candidate pool: {path}")
    require(sha256_file(path) == expected_hash.lower(), f"Candidate-pool hash mismatch: {path}")
    rows = list(read_jsonl(path))
    require(bool(rows), f"Empty candidate pool: {path}")
    require(len({str(row.get('id')) for row in rows}) == len(rows), f"Duplicate ids: {path}")
    for row in rows:
        record_id = str(row.get("id"))
        require(row.get("gold_answer") is not None, f"{record_id}: missing gold answer")
        require("gold_label" not in row, f"{record_id}: inapplicable process label present")
        pool = row.get("candidate_pool")
        require(isinstance(pool, Mapping), f"{record_id}: missing candidate pool")
        require(
            pool.get("candidate_generation_mode") == "full_regeneration",
            f"{record_id}: expected full-regeneration candidate mode",
        )
        require(pool.get("max_iters") == 1, f"{record_id}: expected one-shot pool")
        require(len(pool.get("proposals", [])) <= 1, f"{record_id}: multiple candidates")
    return rows


def answer_error_targeting(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    outcomes = []
    for row in rows:
        flagged = bool(row["candidate_pool"].get("proposals"))
        answer_wrong = not answer_correct(row, row.get("model_answer"))
        outcomes.append((flagged, answer_wrong))
    true_positive = sum(flagged and wrong for flagged, wrong in outcomes)
    false_positive = sum(flagged and not wrong for flagged, wrong in outcomes)
    false_negative = sum(not flagged and wrong for flagged, wrong in outcomes)
    true_negative = sum(not flagged and not wrong for flagged, wrong in outcomes)
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    return {
        "scope": "final_answer_error_targeting_not_process_label_detection",
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "precision": precision,
        "recall": recall,
        "f1": 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "false_positive_rate": false_positive / (false_positive + true_negative)
        if false_positive + true_negative
        else 0.0,
    }


def bootstrap_deltas(
    methods: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    resamples: int,
    seed: int,
    confidence_level: float,
) -> Dict[str, Dict[str, float]]:
    first = next(iter(methods.values()))
    correct_indexes = [index for index, row in enumerate(first) if row["original_correct"]]
    wrong_indexes = [index for index, row in enumerate(first) if not row["original_correct"]]
    require(bool(correct_indexes) and bool(wrong_indexes), "Bootstrap strata must be nonempty")
    rng = random.Random(seed)
    samples = {name: [] for name in methods}
    n = len(first)
    for _ in range(resamples):
        indexes = [rng.choice(correct_indexes) for _ in correct_indexes]
        indexes.extend(rng.choice(wrong_indexes) for _ in wrong_indexes)
        for name, rows in methods.items():
            samples[name].append(
                sum(
                    float(rows[index]["final_correct"])
                    - float(rows[index]["original_correct"])
                    for index in indexes
                )
                / n
            )
    return {
        name: confidence_interval(values, confidence_level)
        for name, values in samples.items()
    }


def load_metrics(path: Path) -> Mapping[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def operation(metrics: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    result = metrics.get("operations", {}).get(name)
    require(isinstance(result, Mapping), f"Missing metrics operation: {name}")
    return result


def build_report(config: Mapping[str, Any]) -> Dict[str, Any]:
    pool_spec = config["candidate_pool"]
    rows = load_self_intervention_pool(
        resolve_path(str(pool_spec["path"])), str(pool_spec["sha256"])
    )
    require(len(rows) == int(config["expected"]["records"]), "Unexpected record count")
    require(
        sum(bool(row["candidate_pool"].get("proposals")) for row in rows)
        == int(config["expected"]["triggered"]),
        "Unexpected trigger count",
    )

    current = config["acceptance"]["current_judge"]
    calibrated = config["acceptance"]["calibrated_support_guard"]
    methods = {
        "original_openai": direct_policy_rows(rows, minimum_risk_improvement=float("inf")),
        "detector_gated_replace": direct_policy_rows(rows, minimum_risk_improvement=None),
        "risk_only": apply_policy_rows(rows, "risk_only", current),
        "calibrated_risk_margin": direct_policy_rows(
            rows,
            minimum_risk_improvement=float(
                config["acceptance"]["calibrated_risk_margin"]["minimum_risk_improvement"]
            ),
        ),
        "current_judge_guard": apply_policy_rows(rows, "judge_guard", current),
        "calibrated_support_guard": apply_policy_rows(rows, "judge_guard", calibrated),
        "oracle_guard": apply_policy_rows(rows, "oracle_guard", current),
    }
    summaries = {name: summarize_policy(values) for name, values in methods.items()}
    bootstrap_cfg = config["bootstrap"]
    intervals = bootstrap_deltas(
        methods,
        resamples=int(bootstrap_cfg["resamples"]),
        seed=int(bootstrap_cfg["seed"]),
        confidence_level=float(bootstrap_cfg["confidence_level"]),
    )

    usage_cfg = config["usage"]
    prior_pool_metrics = load_metrics(resolve_path(str(usage_cfg["prior_triggered_pool_metrics"])))
    completion_generation_metrics = load_metrics(
        resolve_path(str(usage_cfg["base_completion_generation_metrics"]))
    )
    detector_completion_metrics = load_metrics(
        resolve_path(str(usage_cfg["detector_completion_metrics"]))
    )
    intervention_metrics = load_metrics(resolve_path(str(usage_cfg["intervention_metrics"])))
    prior_generation = operation(prior_pool_metrics, "openai.trace_generation")
    completion_generation = operation(completion_generation_metrics, "openai.trace_generation")
    reused_detection = operation(prior_pool_metrics, "openai.step_verification")
    completion_detection = operation(detector_completion_metrics, "openai.step_verification")
    intervention_generation = operation(intervention_metrics, "openai.trace_generation")
    intervention_verification = operation(intervention_metrics, "openai.step_verification")
    intervention_judging = operation(intervention_metrics, "openai.acceptance_judging")

    base_generation_tokens = int(prior_generation["total_tokens"]) + int(
        completion_generation["total_tokens"]
    )
    detection_tokens = int(reused_detection["total_tokens"]) + int(
        completion_detection["total_tokens"]
    )
    generation_tokens = int(intervention_generation["total_tokens"])
    verification_tokens = int(intervention_verification["total_tokens"])
    judging_tokens = int(intervention_judging["total_tokens"])
    usage = {
        "base_generation_tokens": base_generation_tokens,
        "stepguard_detection_tokens": detection_tokens,
        "intervention_generation_tokens": generation_tokens,
        "candidate_verification_tokens": verification_tokens,
        "acceptance_judging_tokens": judging_tokens,
        "marginal_stepguard_tokens_with_judge": detection_tokens
        + generation_tokens
        + verification_tokens
        + judging_tokens,
        "question_to_final_tokens_with_judge": base_generation_tokens
        + detection_tokens
        + generation_tokens
        + verification_tokens
        + judging_tokens,
        "marginal_stepguard_tokens_without_judge": detection_tokens
        + generation_tokens
        + verification_tokens,
        "question_to_final_tokens_without_judge": base_generation_tokens
        + detection_tokens
        + generation_tokens
        + verification_tokens,
    }

    return {
        "analysis_name": config["analysis_name"],
        "study_role": config["study_role"],
        "process_labels_applicable": False,
        "answer_error_targeting": answer_error_targeting(rows),
        "methods": summaries,
        "bootstrap_accuracy_delta_intervals": intervals,
        "bootstrap_protocol": dict(bootstrap_cfg),
        "usage": usage,
        "source_candidate_pool": dict(pool_spec),
    }


def fmt_percent(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def fmt_p(value: float) -> str:
    return "<0.0001" if value < 0.0001 else f"{value:.4f}"


def markdown_report(report: Mapping[str, Any]) -> str:
    targeting = report["answer_error_targeting"]
    lines = [
        "# ProcessBench MATH OpenAI self-intervention study",
        "",
        "This exploratory study starts from one OpenAI-generated trace per question and applies OpenAI-based StepGuard detection, full regeneration, candidate verification, and acceptance judging. ProcessBench process labels describe the original Qwen traces and are not used as labels for these OpenAI traces.",
        "",
        "## Final-answer outcomes",
        "",
        "| Policy | Original | Final | Delta | W->C | C->W | Accepted/attempted | 95% CI for delta | Exact p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in report["methods"].items():
        interval = report["bootstrap_accuracy_delta_intervals"][name]
        lines.append(
            f"| {name.replace('_', ' ')} | {fmt_percent(metrics['original_accuracy'])} | "
            f"{fmt_percent(metrics['final_accuracy'])} | {fmt_percent(metrics['accuracy_delta'])} | "
            f"{metrics['wrong_to_correct']} | {metrics['correct_to_wrong']} | "
            f"{metrics['accepted']}/{metrics['attempted']} | "
            f"[{fmt_percent(interval['lower'])}, {fmt_percent(interval['upper'])}] | "
            f"{fmt_p(metrics['mcnemar_exact_p_value'])} |"
        )
    usage = report["usage"]
    lines.extend(
        [
            "",
            "## Answer-error targeting diagnostic",
            "",
            f"- Flagged wrong-answer traces: {targeting['true_positive']}",
            f"- Flagged correct-answer traces: {targeting['false_positive']}",
            f"- Unflagged wrong-answer traces: {targeting['false_negative']}",
            f"- Unflagged correct-answer traces: {targeting['true_negative']}",
            f"- Answer-error targeting precision / recall / F1: {fmt_percent(targeting['precision'])} / {fmt_percent(targeting['recall'])} / {targeting['f1']:.3f}",
            "- These are final-answer targeting metrics, not ProcessBench process-detection metrics.",
            "",
            "## Provider-token accounting",
            "",
            f"- Initial 400 OpenAI generations: {usage['base_generation_tokens']:,} tokens.",
            f"- StepGuard detection over 400 traces: {usage['stepguard_detection_tokens']:,} tokens.",
            f"- Sixty-six intervention generations: {usage['intervention_generation_tokens']:,} tokens.",
            f"- Candidate verification: {usage['candidate_verification_tokens']:,} tokens.",
            f"- Acceptance judging: {usage['acceptance_judging_tokens']:,} tokens.",
            f"- Marginal StepGuard pipeline with judge: {usage['marginal_stepguard_tokens_with_judge']:,} tokens.",
            f"- Total initial generation plus StepGuard with judge: {usage['question_to_final_tokens_with_judge']:,} tokens.",
            "",
            "## Scope",
            "",
            "- The OpenAI base traces were reconstructed from two gold-blind generation waves using the same pinned model, prompt, temperature, and output budget.",
            "- Acceptance-policy variants are offline replays over one frozen candidate per triggered trace.",
            "- Development-derived policies are exploratory because the 400-record cohort had already been examined before this analysis.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze the OpenAI self-intervention MATH study")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    report = build_report(config)
    output_dir = resolve_path(str(config["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output_dir / "openai_self_intervention_report.json", report)
    markdown = markdown_report(report)
    (output_dir / "openai_self_intervention_report.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"Reports written to {output_dir}")


if __name__ == "__main__":
    main()
