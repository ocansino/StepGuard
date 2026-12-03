from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_processbench_math_challenge import (
    apply_policy_rows,
    candidate_summary,
    detector_summary,
    fmt_p_value,
    fmt_percent,
    mcnemar_exact_p_value,
    sha256_file,
    stratified_bootstrap,
    summarize_policy,
    validate_pairing,
)
from src.io_utils import read_json, read_jsonl, write_json_atomic


POLICIES = (
    "risk_only",
    "strict_judge_guard",
    "judge_guard",
    "oracle_guard",
)
ACCEPTANCE = {
    "support_tolerance": 0.05,
    "max_regression_risk": 0.35,
    "improvement_threshold": 0.02,
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_pool(path: Path, expected_mode: str) -> list[Dict[str, Any]]:
    require(path.exists(), f"Missing candidate pool: {path}")
    rows = list(read_jsonl(path))
    require(len(rows) == 300, f"Expected 300 records in {path}, found {len(rows)}")
    require(
        len({str(row.get("id")) for row in rows}) == len(rows),
        f"Duplicate ids in {path}",
    )
    for row in rows:
        record_id = str(row.get("id"))
        require(row.get("gold_answer") is not None, f"{record_id}: missing gold")
        pool = row.get("candidate_pool")
        require(isinstance(pool, Mapping), f"{record_id}: missing candidate pool")
        require(
            pool.get("candidate_generation_mode") == expected_mode,
            f"{record_id}: expected {expected_mode}",
        )
        require(pool.get("max_iters") == 1, f"{record_id}: expected one shot")
        require(
            len(pool.get("proposals", [])) <= 1,
            f"{record_id}: more than one proposal",
        )
    return rows


def execution_audit(path: Path) -> Dict[str, Any]:
    payload = read_json(path)
    operations = {}
    for name, operation in dict(payload.get("operations") or {}).items():
        error_types = dict(operation.get("error_types") or {})
        operations[name] = {
            "logical_calls": int(operation.get("logical_calls", 0)),
            "attempts": int(operation.get("attempts", 0)),
            "retries": int(operation.get("retries", 0)),
            "successes": int(operation.get("successes", 0)),
            "failures": int(operation.get("failures", 0)),
            "input_tokens": int(operation.get("input_tokens", 0)),
            "output_tokens": int(operation.get("output_tokens", 0)),
            "total_tokens": int(operation.get("total_tokens", 0)),
            "max_output_tokens_observed": int(
                operation.get("max_output_tokens_observed", 0)
            ),
            "output_token_limit_hits": int(
                operation.get("output_token_limit_hits", 0)
            ),
            "response_statuses": dict(operation.get("response_statuses") or {}),
            "incomplete_reasons": dict(operation.get("incomplete_reasons") or {}),
            "error_types": error_types,
            "rate_limit_errors": int(error_types.get("RateLimitError", 0)),
        }
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "wall_time_seconds": float(payload.get("wall_time_seconds", 0.0)),
        "records_processed": int(payload.get("records_processed", 0)),
        "totals": dict(payload.get("totals") or {}),
        "operations": operations,
    }


def candidate_attempt_summary(rows: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    triggered = 0
    proposals = 0
    generation_errors = 0
    judge_errors = 0
    for row in rows:
        pool = row["candidate_pool"]
        if pool["original_score"].get("earliest_bad_step") is not None:
            triggered += 1
        proposals_for_row = list(pool.get("proposals", []))
        proposals += len(proposals_for_row)
        generation_errors += len(pool.get("generation_errors", []))
        judge_errors += sum(
            proposal.get("judge_error") is not None
            for proposal in proposals_for_row
        )
    return {
        "triggered": triggered,
        "proposals_produced": proposals,
        "generation_errors": generation_errors,
        "judge_errors": judge_errors,
    }


def task_name(row: Mapping[str, Any]) -> str:
    benchmark = row.get("benchmark")
    if isinstance(benchmark, Mapping) and benchmark.get("task"):
        return str(benchmark["task"])
    metadata = row.get("metadata")
    if isinstance(metadata, Mapping) and metadata.get("bigbench_mistake_task"):
        return str(metadata["bigbench_mistake_task"])
    return "unknown"


def build_report(
    *,
    suffix_path: Path,
    full_path: Path,
    suffix_metrics_path: Path,
    full_metrics_path: Path,
    bootstrap_resamples: int = 10000,
    bootstrap_seed: int = 20261016,
) -> Dict[str, Any]:
    suffix = load_pool(suffix_path, "suffix_repair")
    full = load_pool(full_path, "full_regeneration")
    validate_pairing(suffix, full)
    sources = {"suffix_repair": suffix, "full_regeneration": full}
    policy_rows = {
        mode: {
            policy: apply_policy_rows(rows, policy, ACCEPTANCE)
            for policy in POLICIES
        }
        for mode, rows in sources.items()
    }
    modes = {
        mode: {
            "candidate": candidate_summary(rows),
            "attempts": candidate_attempt_summary(rows),
            "policies": {
                policy: summarize_policy(policy_rows[mode][policy])
                for policy in POLICIES
            },
        }
        for mode, rows in sources.items()
    }
    repair_scope = {}
    for policy in POLICIES:
        suffix_policy = policy_rows["suffix_repair"][policy]
        full_policy = policy_rows["full_regeneration"][policy]
        full_only = sum(
            full_row["final_correct"] and not suffix_row["final_correct"]
            for suffix_row, full_row in zip(suffix_policy, full_policy)
        )
        suffix_only = sum(
            suffix_row["final_correct"] and not full_row["final_correct"]
            for suffix_row, full_row in zip(suffix_policy, full_policy)
        )
        repair_scope[policy] = {
            "full_only_correct": full_only,
            "suffix_only_correct": suffix_only,
            "accuracy_difference": (full_only - suffix_only) / len(suffix),
            "mcnemar_exact_p_value": mcnemar_exact_p_value(
                full_only, suffix_only
            ),
        }

    by_task: Dict[str, Any] = {}
    for task in sorted({task_name(row) for row in suffix}):
        indexes = [
            index for index, row in enumerate(suffix) if task_name(row) == task
        ]
        by_task[task] = {
            mode: {
                policy: summarize_policy(
                    [policy_rows[mode][policy][index] for index in indexes]
                )
                for policy in POLICIES
            }
            for mode in sources
        }

    bootstrap = stratified_bootstrap(
        policy_rows,
        POLICIES,
        resamples=bootstrap_resamples,
        seed=bootstrap_seed,
        confidence_level=0.95,
    )
    return {
        "schema_version": 1,
        "analysis": "bigbench_mistake_nonmath_intervention_v1",
        "protocol_role": "secondary_post_detector_unblinding_intervention_extension",
        "records": len(suffix),
        "candidate_pool_hashes": {
            "suffix_repair": sha256_file(suffix_path),
            "full_regeneration": sha256_file(full_path),
        },
        "detector": detector_summary(suffix),
        "modes": modes,
        "repair_scope": repair_scope,
        "by_task": by_task,
        "execution": {
            "suffix_repair": execution_audit(suffix_metrics_path),
            "full_regeneration": execution_audit(full_metrics_path),
        },
        "bootstrap": bootstrap,
        "bootstrap_protocol": {
            "method": "paired_stratified_nonparametric_percentile_bootstrap",
            "strata": "original_answer_correctness",
            "resamples": bootstrap_resamples,
            "seed": bootstrap_seed,
            "confidence_level": 0.95,
        },
    }


def markdown_report(report: Mapping[str, Any]) -> str:
    lines = [
        "# BIG-Bench Mistake Non-Math Intervention Study",
        "",
        "This is a secondary intervention extension specified after the detector results were unblinded. Candidate generation remained gold-blind, and candidate modes, acceptance policies, and measurements were frozen before candidate generation and outcome analysis.",
        "",
        "## Answer outcomes",
        "",
        "| Candidate mode | Policy | Original | Final | Delta | W->C | C->W | Accepted/attempted | 95% CI | Exact p |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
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
            "## Per-task updated-judge outcomes",
            "",
            "| Task | Candidate mode | Original | Final | Delta | W->C | C->W |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for task, task_report in report["by_task"].items():
        for mode, policies in task_report.items():
            metrics = policies["judge_guard"]
            lines.append(
                f"| {task.replace('_', ' ')} | {mode.replace('_', ' ')} | "
                f"{fmt_percent(metrics['original_accuracy'])} | "
                f"{fmt_percent(metrics['final_accuracy'])} | "
                f"{fmt_percent(metrics['accuracy_delta'])} | "
                f"{metrics['wrong_to_correct']} | {metrics['correct_to_wrong']} |"
            )
    lines.extend(["", "## Provider usage and output-budget audit", ""])
    for mode, audit in report["execution"].items():
        totals = audit["totals"]
        lines.append(
            f"- {mode.replace('_', ' ')}: {int(totals.get('logical_calls', 0))} logical calls, "
            f"{int(totals.get('total_tokens', 0)):,} total tokens, "
            f"{int(totals.get('retries', 0))} retries, "
            f"{int(totals.get('failures', 0))} failures, "
            f"{audit['wall_time_seconds']:.1f} seconds."
        )
        for operation_name, operation in audit["operations"].items():
            lines.append(
                f"  - {operation_name}: {operation['logical_calls']} calls, "
                f"{operation['total_tokens']:,} tokens, max output "
                f"{operation['max_output_tokens_observed']}, "
                f"{operation['output_token_limit_hits']} output-limit hits, "
                f"{operation['rate_limit_errors']} recorded 429/rate-limit errors."
            )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "The intervention outcomes evaluate whether frozen task-guided routing, one-shot candidate generation, and regression-aware acceptance transfer beyond mathematics. Oracle guard is diagnostic only. Because this extension was specified after detector unblinding, it should be reported as secondary rather than confirmatory.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze the frozen BIG-Bench Mistake intervention study",
    )
    parser.add_argument("--suffix-pool", type=Path, required=True)
    parser.add_argument("--full-pool", type=Path, required=True)
    parser.add_argument("--suffix-metrics", type=Path, required=True)
    parser.add_argument("--full-metrics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261016)
    args = parser.parse_args()
    report = build_report(
        suffix_path=args.suffix_pool,
        full_path=args.full_pool,
        suffix_metrics_path=args.suffix_metrics,
        full_metrics_path=args.full_metrics,
        bootstrap_resamples=args.bootstrap_resamples,
        bootstrap_seed=args.bootstrap_seed,
    )
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output_dir / "intervention_report.json", report)
    markdown = markdown_report(report)
    (output_dir / "intervention_report.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"Reports written to {output_dir}")


if __name__ == "__main__":
    main()

