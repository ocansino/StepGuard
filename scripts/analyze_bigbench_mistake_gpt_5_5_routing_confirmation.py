from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_gpt_5_5_cost_accuracy_frontier import (
    estimate_cost,
    mode_selection,
)
from scripts.analyze_processbench_math_challenge import require, sha256_file
from scripts.analyze_selective_routing import summarize_selected
from scripts.analyze_unconditional_regeneration_control import (
    paired_comparison,
)
from src.io_utils import read_jsonl, write_json_atomic
from src.task_profiles import normalize_bigbench_mistake_answer


LEADING_CHOICE_RE = re.compile(r"^\s*\(?([A-Za-z])\)?(?:[.):]|\s|$)")


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_hashed_jsonl(spec: Mapping[str, Any], label: str) -> list[Dict[str, Any]]:
    path = resolve_path(str(spec["path"]))
    require(path.exists(), f"Missing {label}: {path}")
    require(sha256_file(path) == str(spec["sha256"]).lower(), f"{label} hash mismatch")
    return list(read_jsonl(path))


def load_hashed_json(path_value: str, sha256: str, label: str) -> Dict[str, Any]:
    path = resolve_path(path_value)
    require(path.exists(), f"Missing {label}: {path}")
    require(sha256_file(path) == sha256.lower(), f"{label} hash mismatch")
    return json.loads(path.read_text(encoding="utf-8"))


def audited_answer_correct(answer: Any, gold_answer: Any) -> bool:
    gold = normalize_bigbench_mistake_answer(gold_answer)
    candidate = normalize_bigbench_mistake_answer(answer)
    if candidate == gold:
        return True
    if gold is not None and len(gold) == 1 and gold.isalpha():
        match = LEADING_CHOICE_RE.match(str(answer or ""))
        return bool(match and match.group(1).upper() == gold.upper())
    return False


def task_name(row: Mapping[str, Any]) -> str:
    benchmark = row.get("benchmark")
    if isinstance(benchmark, Mapping) and benchmark.get("task"):
        return str(benchmark["task"])
    metadata = row.get("metadata")
    if isinstance(metadata, Mapping) and metadata.get("bigbench_mistake_task"):
        return str(metadata["bigbench_mistake_task"])
    raise ValueError(f"Missing BIG-Bench task for {row.get('id')}")


def summarize_by_task(
    records: Sequence[Mapping[str, Any]], selection: Sequence[bool]
) -> Dict[str, Any]:
    result = {}
    for task in sorted({str(record["task"]) for record in records}):
        indexes = [index for index, record in enumerate(records) if record["task"] == task]
        result[task] = summarize_selected(
            [records[index] for index in indexes],
            [selection[index] for index in indexes],
        )
    return result


def scaled_usage(usage: Mapping[str, Any], fraction: float) -> Dict[str, float]:
    return {
        key: float(usage.get(key, 0)) * fraction
        for key in ("input_tokens", "output_tokens", "total_tokens", "reasoning_output_tokens")
    }


def build_report(config: Mapping[str, Any]) -> Dict[str, Any]:
    protocol = load_hashed_json(
        str(config["protocol"]["path"]),
        str(config["protocol"]["sha256"]),
        "protocol",
    )
    inputs = load_hashed_jsonl(config["inputs"], "inputs")
    labels = load_hashed_jsonl(config["labels"], "labels")
    predictions = load_hashed_jsonl(config["detector"], "detector predictions")
    generations = load_hashed_jsonl(config["generation"], "GPT-5.5 generations")
    require(len(inputs) == len(labels) == len(predictions) == len(generations) == 300, "Expected 300 paired records")

    labels_by_id = {str(row["id"]): row for row in labels}
    prediction_by_id = {str(row["id"]): row for row in predictions}
    generation_by_id = {str(row["id"]): row for row in generations}
    require(len(labels_by_id) == len(prediction_by_id) == len(generation_by_id) == 300, "Duplicate ids")

    included_tasks = set(str(value) for value in config["protocol"]["included_tasks"])
    scoped_inputs = [row for row in inputs if task_name(row) in included_tasks]
    require(len(scoped_inputs) == int(config["protocol"]["included_records"]), "Scoped count mismatch")

    records = []
    for source in scoped_inputs:
        record_id = str(source["id"])
        label = labels_by_id[record_id]
        prediction = prediction_by_id[record_id]
        generation = generation_by_id[record_id]
        require(str(generation.get("model_trace", "")).strip(), f"Included generation is incomplete: {record_id}")
        score = prediction["stepguard_score"]
        risks = [float(value) for value in score["risks"]]
        contradictions = [float(value) for value in score["scores"]["contradiction"]]
        require(risks and contradictions, f"Missing detector scores: {record_id}")
        records.append(
            {
                "id": record_id,
                "task": task_name(source),
                "original_correct": audited_answer_correct(source.get("model_answer"), label["gold_answer"]),
                "regenerated_correct": audited_answer_correct(generation.get("model_answer"), label["gold_answer"]),
                "max_risk": max(risks),
                "max_nli_contradiction": max(contradictions),
            }
        )

    detector_metrics = load_hashed_json(
        str(config["detector"]["metrics_path"]),
        str(config["detector"]["metrics_sha256"]),
        "detector metrics",
    )
    generation_metrics = load_hashed_json(
        str(config["generation"]["metrics_path"]),
        str(config["generation"]["metrics_sha256"]),
        "generation metrics",
    )
    failed_retry_metrics = load_hashed_json(
        str(config["failed_retry"]["metrics_path"]),
        str(config["failed_retry"]["metrics_sha256"]),
        "failed retry metrics",
    )

    total_records = int(config["protocol"]["original_records"])
    scope_fraction = len(records) / total_records
    detector_usage = scaled_usage(detector_metrics["totals"], scope_fraction)
    first_pass_usage = generation_metrics["totals"]
    failed_records = int(config["generation"]["failed_records"])
    output_cap = int(config["generation"]["first_pass_output_cap"])
    completed_generation_usage = {
        "input_tokens": float(first_pass_usage["input_tokens"]) * scope_fraction,
        "output_tokens": float(first_pass_usage["output_tokens"]) - failed_records * output_cap,
        "reasoning_output_tokens": max(
            0.0,
            float(first_pass_usage.get("reasoning_output_tokens", 0)) - failed_records * output_cap,
        ),
    }
    completed_generation_usage["total_tokens"] = (
        completed_generation_usage["input_tokens"] + completed_generation_usage["output_tokens"]
    )
    pricing = config["pricing"]
    detector_cost = estimate_cost(detector_usage, pricing["gpt_5_4_mini"])
    full_generation_cost = estimate_cost(completed_generation_usage, pricing["gpt_5_5"])

    full_selection = [True] * len(records)
    original_selection = [False] * len(records)
    original = summarize_selected(records, original_selection)
    full = summarize_selected(records, full_selection)
    modes = {}
    for name, spec in config["policies"].items():
        selection = mode_selection(records, spec)
        summary = summarize_selected(records, selection)
        routes = int(summary["generation_calls"])
        generation_cost = full_generation_cost["total_usd"] * routes / len(records)
        end_to_end = detector_cost["total_usd"] + generation_cost
        modes[name] = {
            "label": spec["label"],
            "status": spec["status"],
            "threshold": spec.get("threshold"),
            "configured_budget": spec.get("budget"),
            "summary": summary,
            "by_task": summarize_by_task(records, selection),
            "paired_vs_full": paired_comparison(
                [
                    {"id": record["id"], "original_correct": record["original_correct"], "final_correct": record["regenerated_correct"] if selected else record["original_correct"]}
                    for record, selected in zip(records, selection)
                ],
                [
                    {"id": record["id"], "original_correct": record["original_correct"], "final_correct": record["regenerated_correct"]}
                    for record in records
                ],
            ),
            "cost": {
                "detector_usd_estimate": detector_cost["total_usd"],
                "generation_usd_estimate": generation_cost,
                "end_to_end_usd_estimate": end_to_end,
                "savings_fraction_estimate": 1.0 - end_to_end / full_generation_cost["total_usd"],
            },
        }

    return {
        "analysis_name": config["analysis_name"],
        "study_role": config["study_role"],
        "scope": config["protocol"],
        "original": original,
        "unconditional_gpt_5_5": {
            "summary": full,
            "by_task": summarize_by_task(records, full_selection),
            "generation_cost": full_generation_cost,
        },
        "modes": modes,
        "usage": {
            "detector_scoped_estimate": detector_usage,
            "completed_generation_estimate": completed_generation_usage,
            "detector_cost": detector_cost,
            "full_generation_cost": full_generation_cost,
            "failed_first_pass": first_pass_usage,
            "failed_retry": failed_retry_metrics["totals"],
            "pricing": pricing,
        },
        "scoring_audit": {
            "rule": "exact normalized answer, plus a leading multiple-choice letter when the gold answer is a single choice",
            "reason": "GPT-5.5 often returned '(A) option text' while frozen gold stores '(A)'",
        },
        "interpretation_constraints": [
            "The two-task scope was frozen after completion-status inspection and before label access.",
            "Word sorting was excluded because of a systematic output-budget failure and financial constraints, not answer outcomes.",
            "Performance coverage was transferred from 335/400 MATH records to 168/200 records before unblinding.",
            "Selective generation and scoped detector costs are pooled-mean estimates because per-record usage was not retained.",
            "The failed word-sorting calls and retry are reported as execution costs but excluded from the hypothetical two-task deployment estimate.",
            "Configured retail-equivalent prices must be reverified before publication.",
        ],
    }


def pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def markdown_report(report: Mapping[str, Any]) -> str:
    full = report["unconditional_gpt_5_5"]
    lines = [
        "# BIG-Bench Mistake cross-tier routing confirmation",
        "",
        "This analysis covers the 200 fully completed logical-deduction and object-tracking records. Word sorting was excluded under a pre-unblinding scope amendment after systematic output-budget failure and depletion of the prepaid research budget.",
        "",
        "## Pooled results",
        "",
        "| Mode | GPT-5.5 calls | W->C | C->W | Final accuracy | Accuracy gap to full | Estimated cost | Estimated savings |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in report["modes"].values():
        summary = mode["summary"]
        cost = mode["cost"]
        gap = full["summary"]["final_accuracy"] - summary["final_accuracy"]
        lines.append(
            f"| {mode['label']} | {summary['generation_calls']} | {summary['wrong_to_correct']} | "
            f"{summary['correct_to_wrong']} | {pct(summary['final_accuracy'])} | {pct(gap)} | "
            f"${cost['end_to_end_usd_estimate']:.3f} | {pct(cost['savings_fraction_estimate'])} |"
        )
    full_summary = full["summary"]
    lines.append(
        f"| Full GPT-5.5 | 200 | {full_summary['wrong_to_correct']} | {full_summary['correct_to_wrong']} | "
        f"{pct(full_summary['final_accuracy'])} | 0.00% | ${full['generation_cost']['total_usd']:.3f} | 0.00% |"
    )
    lines.extend(["", "## Per-task accuracy", "", "| Mode | Logical deduction | Object tracking |", "|---|---:|---:|"])
    for mode in report["modes"].values():
        lines.append(
            f"| {mode['label']} | {pct(mode['by_task']['logical_deduction']['final_accuracy'])} | "
            f"{pct(mode['by_task']['tracking_shuffled_objects']['final_accuracy'])} |"
        )
    lines.append(
        f"| Full GPT-5.5 | {pct(full['by_task']['logical_deduction']['final_accuracy'])} | "
        f"{pct(full['by_task']['tracking_shuffled_objects']['final_accuracy'])} |"
    )
    lines.extend(["", "## Scope and execution disclosure", ""])
    lines.extend(f"- {item}" for item in report["interpretation_constraints"])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze the completed BIG-Bench routing confirmation scope")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    report = build_report(config)
    output_dir = resolve_path(str(config["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output_dir / "routing_confirmation_report.json", report)
    markdown = markdown_report(report)
    (output_dir / "routing_confirmation_report.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"Reports written to {output_dir}")


if __name__ == "__main__":
    main()

