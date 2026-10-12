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
    load_pool,
    mcnemar_exact_p_value,
    require,
    sha256_file,
)
from src.io_utils import read_jsonl, write_json_atomic


GOLD_FIELDS = {
    "gold_answer",
    "gold_label",
    "gold_earliest_bad_step",
    "final_answer_correct",
}


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_jsonl_with_hash(spec: Mapping[str, Any], description: str) -> list[Dict[str, Any]]:
    path = resolve_path(str(spec["path"]))
    require(path.exists(), f"Missing {description}: {path}")
    require(
        sha256_file(path) == str(spec["sha256"]).lower(),
        f"{description.capitalize()} hash mismatch: {path}",
    )
    rows = list(read_jsonl(path))
    require(bool(rows), f"Empty {description}: {path}")
    require(
        len({str(row.get('id')) for row in rows}) == len(rows),
        f"Duplicate ids in {description}: {path}",
    )
    return rows


def make_outcome(record_id: str, original_correct: bool, final_correct: bool) -> Dict[str, Any]:
    return {
        "id": record_id,
        "original_correct": original_correct,
        "final_correct": final_correct,
    }


def summarize_outcomes(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    require(n > 0, "Cannot summarize no outcomes")
    original_correct = sum(bool(row["original_correct"]) for row in rows)
    final_correct = sum(bool(row["final_correct"]) for row in rows)
    wrong_to_correct = sum(
        not row["original_correct"] and row["final_correct"] for row in rows
    )
    correct_to_wrong = sum(
        row["original_correct"] and not row["final_correct"] for row in rows
    )
    return {
        "records": n,
        "original_correct": original_correct,
        "final_correct": final_correct,
        "original_accuracy": original_correct / n,
        "final_accuracy": final_correct / n,
        "accuracy_delta": (final_correct - original_correct) / n,
        "wrong_to_correct": wrong_to_correct,
        "correct_to_wrong": correct_to_wrong,
        "mcnemar_exact_p_value": mcnemar_exact_p_value(
            wrong_to_correct, correct_to_wrong
        ),
    }


def paired_comparison(
    first: Sequence[Mapping[str, Any]],
    second: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    require(len(first) == len(second), "Paired methods have different record counts")
    for first_row, second_row in zip(first, second):
        require(first_row["id"] == second_row["id"], "Paired methods have different id order")
    second_only = sum(
        bool(second_row["final_correct"]) and not bool(first_row["final_correct"])
        for first_row, second_row in zip(first, second)
    )
    first_only = sum(
        bool(first_row["final_correct"]) and not bool(second_row["final_correct"])
        for first_row, second_row in zip(first, second)
    )
    return {
        "accuracy_difference": (second_only - first_only) / len(first),
        "second_only_correct": second_only,
        "first_only_correct": first_only,
        "mcnemar_exact_p_value": mcnemar_exact_p_value(second_only, first_only),
    }


def bootstrap_methods(
    methods: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    resamples: int,
    seed: int,
    confidence_level: float,
) -> Dict[str, Any]:
    names = list(methods)
    first = methods[names[0]]
    correct_indexes = [index for index, row in enumerate(first) if row["original_correct"]]
    wrong_indexes = [index for index, row in enumerate(first) if not row["original_correct"]]
    require(bool(correct_indexes) and bool(wrong_indexes), "Bootstrap strata must be nonempty")
    rng = random.Random(seed)
    deltas = {name: [] for name in names}
    pair_names = [
        ("detector_gated_replace", "unconditional_regeneration"),
        ("unconditional_regeneration", "judge_guard"),
        ("risk_only", "judge_guard"),
    ]
    differences = {f"{first_name}_to_{second_name}": [] for first_name, second_name in pair_names}
    n = len(first)
    for _ in range(resamples):
        indexes = [rng.choice(correct_indexes) for _ in correct_indexes]
        indexes.extend(rng.choice(wrong_indexes) for _ in wrong_indexes)
        for name, rows in methods.items():
            deltas[name].append(
                sum(
                    float(rows[index]["final_correct"])
                    - float(rows[index]["original_correct"])
                    for index in indexes
                )
                / n
            )
        for first_name, second_name in pair_names:
            differences[f"{first_name}_to_{second_name}"].append(
                sum(
                    float(methods[second_name][index]["final_correct"])
                    - float(methods[first_name][index]["final_correct"])
                    for index in indexes
                )
                / n
            )
    return {
        "accuracy_delta_intervals": {
            name: confidence_interval(values, confidence_level)
            for name, values in deltas.items()
        },
        "paired_difference_intervals": {
            name: confidence_interval(values, confidence_level)
            for name, values in differences.items()
        },
    }


def operation_totals(path: Path, operation: str) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    operations = payload.get("operations", {})
    require(operation in operations, f"Missing operation {operation}: {path}")
    return dict(operations[operation])


def total_totals(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(payload.get("totals"), dict), f"Missing totals: {path}")
    return dict(payload["totals"])


def build_report(config: Mapping[str, Any]) -> Dict[str, Any]:
    pool_spec = config["full_regeneration_candidate_pool"]
    pool_path = resolve_path(str(pool_spec["path"]))
    source_rows = load_pool(
        pool_path,
        str(pool_spec["sha256"]),
        "full_regeneration",
    )
    require(
        len(source_rows) == int(config["expected"]["records"]),
        "Unexpected source record count",
    )

    completion_rows = load_jsonl_with_hash(
        config["untriggered_completion"], "untriggered completion"
    )
    completion_inputs = load_jsonl_with_hash(
        config["untriggered_inputs"], "untriggered inputs"
    )
    completion_ids = [str(row["id"]) for row in completion_rows]
    require(
        completion_ids == [str(row["id"]) for row in completion_inputs],
        "Completion ids/order do not match frozen inputs",
    )
    require(
        all(not (GOLD_FIELDS & set(row)) for row in completion_rows),
        "Completion artifact contains gold fields",
    )
    expected_model = str(config["generation_contract"]["model"])
    expected_prompt = str(config["generation_contract"]["prompt_id"])
    require(
        all(row.get("model") == expected_model for row in completion_rows),
        "Completion model mismatch",
    )
    require(
        all(row.get("prompt_id") == expected_prompt for row in completion_rows),
        "Completion prompt mismatch",
    )
    require(
        all(str(row.get("model_trace", "")).strip() for row in completion_rows),
        "Completion contains an empty trace",
    )
    require(
        all(str(row.get("model_answer", "")).strip() for row in completion_rows),
        "Completion contains an empty answer",
    )

    completion_by_id = {str(row["id"]): row for row in completion_rows}
    triggered_ids = {
        str(row["id"])
        for row in source_rows
        if row["candidate_pool"].get("proposals")
    }
    untriggered_ids = {str(row["id"]) for row in source_rows} - triggered_ids
    require(
        len(triggered_ids) == int(config["expected"]["triggered"]),
        "Unexpected triggered record count",
    )
    require(
        set(completion_by_id) == untriggered_ids,
        "Completion ids are not exactly the detector-negative complement",
    )

    original_rows = []
    unconditional_rows = []
    gated_rows = []
    for source in source_rows:
        record_id = str(source["id"])
        original_correct = answer_correct(source, source.get("model_answer"))
        proposals = source["candidate_pool"].get("proposals", [])
        if proposals:
            regenerated_answer = proposals[0].get("candidate_answer")
        else:
            regenerated_answer = completion_by_id[record_id].get("model_answer")
        regenerated_correct = answer_correct(source, regenerated_answer)
        gated_correct = regenerated_correct if proposals else original_correct
        original_rows.append(make_outcome(record_id, original_correct, original_correct))
        unconditional_rows.append(
            make_outcome(record_id, original_correct, regenerated_correct)
        )
        gated_rows.append(make_outcome(record_id, original_correct, gated_correct))

    applied = {
        policy: apply_policy_rows(source_rows, policy, config["acceptance"])
        for policy in ("risk_only", "judge_guard", "oracle_guard")
    }
    methods = {
        "original": original_rows,
        "unconditional_regeneration": unconditional_rows,
        "detector_gated_replace": gated_rows,
        "risk_only": applied["risk_only"],
        "judge_guard": applied["judge_guard"],
        "oracle_guard": applied["oracle_guard"],
    }
    summaries = {name: summarize_outcomes(rows) for name, rows in methods.items()}
    comparisons = {
        "detector_gated_to_unconditional": paired_comparison(
            methods["detector_gated_replace"], methods["unconditional_regeneration"]
        ),
        "unconditional_to_judge_guard": paired_comparison(
            methods["unconditional_regeneration"], methods["judge_guard"]
        ),
        "risk_only_to_judge_guard": paired_comparison(
            methods["risk_only"], methods["judge_guard"]
        ),
    }
    bootstrap_cfg = config["bootstrap"]
    bootstrap = bootstrap_methods(
        methods,
        resamples=int(bootstrap_cfg["resamples"]),
        seed=int(bootstrap_cfg["seed"]),
        confidence_level=float(bootstrap_cfg["confidence_level"]),
    )

    metrics = config["metrics"]
    triggered_generation = operation_totals(
        resolve_path(str(metrics["triggered_candidate_pool"])),
        "openai.trace_generation",
    )
    completion_generation = operation_totals(
        resolve_path(str(metrics["untriggered_completion"])),
        "openai.trace_generation",
    )
    detector_totals = total_totals(resolve_path(str(metrics["detector"])))
    pool_totals = total_totals(resolve_path(str(metrics["triggered_candidate_pool"])))
    usage = {
        "unconditional_generation": {
            "logical_calls": triggered_generation["logical_calls"]
            + completion_generation["logical_calls"],
            "input_tokens": triggered_generation["input_tokens"]
            + completion_generation["input_tokens"],
            "output_tokens": triggered_generation["output_tokens"]
            + completion_generation["output_tokens"],
            "total_tokens": triggered_generation["total_tokens"]
            + completion_generation["total_tokens"],
        },
        "detector_gated_generation": {
            key: triggered_generation[key]
            for key in ("logical_calls", "input_tokens", "output_tokens", "total_tokens")
        },
        "recorded_detector_plus_full_candidate_pipeline": {
            "logical_calls_including_local_operations": detector_totals["logical_calls"]
            + pool_totals["logical_calls"],
            "provider_reported_total_tokens": detector_totals["total_tokens"]
            + pool_totals["total_tokens"],
        },
        "notes": [
            "Generation-only totals exclude the cost of producing the original traces.",
            "The unconditional baseline combines the frozen 215 triggered generations with the later gold-blind 185-record completion wave.",
            "The recorded StepGuard pipeline total includes original detection, candidate generation, candidate verification, and acceptance judging; it is not directly comparable to generation-only tokens as an end-to-end efficiency estimate.",
        ],
    }

    return {
        "analysis_name": config["analysis_name"],
        "protocol_role": config["protocol_role"],
        "source_artifacts": {
            "full_regeneration_candidate_pool": dict(pool_spec),
            "untriggered_completion": dict(config["untriggered_completion"]),
            "untriggered_inputs": dict(config["untriggered_inputs"]),
        },
        "coverage": {
            "records": len(source_rows),
            "detector_positive_candidates": len(triggered_ids),
            "detector_negative_completion_candidates": len(completion_rows),
        },
        "methods": summaries,
        "paired_comparisons": comparisons,
        "bootstrap": bootstrap,
        "bootstrap_protocol": dict(bootstrap_cfg),
        "usage": usage,
    }


def fmt_percent(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def fmt_p(value: float) -> str:
    return "<0.0001" if value < 0.0001 else f"{value:.4f}"


def markdown_report(report: Mapping[str, Any]) -> str:
    lines = [
        "# Unconditional regeneration control",
        "",
        "This is a secondary, post-unblinding diagnostic control. The 185 completion inputs were the deterministic detector-negative complement, contained no gold labels, and used the same generation model and prompt as the 215 frozen detector-positive candidates.",
        "",
        "## Accuracy and transitions",
        "",
        "| Method | Generated | Original | Final | Delta | W->C | C->W | 95% CI for delta | Exact p vs original |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    generated = {
        "original": 0,
        "unconditional_regeneration": report["coverage"]["records"],
        "detector_gated_replace": report["coverage"]["detector_positive_candidates"],
        "risk_only": report["coverage"]["detector_positive_candidates"],
        "judge_guard": report["coverage"]["detector_positive_candidates"],
        "oracle_guard": report["coverage"]["detector_positive_candidates"],
    }
    for name, metrics in report["methods"].items():
        interval = report["bootstrap"]["accuracy_delta_intervals"][name]
        lines.append(
            f"| {name.replace('_', ' ')} | {generated[name]} | "
            f"{fmt_percent(metrics['original_accuracy'])} | {fmt_percent(metrics['final_accuracy'])} | "
            f"{fmt_percent(metrics['accuracy_delta'])} | {metrics['wrong_to_correct']} | "
            f"{metrics['correct_to_wrong']} | [{fmt_percent(interval['lower'])}, "
            f"{fmt_percent(interval['upper'])}] | {fmt_p(metrics['mcnemar_exact_p_value'])} |"
        )
    lines.extend(
        [
            "",
            "## Direct paired comparisons",
            "",
            "The difference is second method minus first method.",
            "",
            "| Comparison | Accuracy difference | 95% CI | Second-only correct | First-only correct | Exact paired p |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    comparison_intervals = report["bootstrap"]["paired_difference_intervals"]
    comparison_labels = {
        "detector_gated_to_unconditional": (
            "detector-gated replace -> unconditional",
            "detector_gated_replace_to_unconditional_regeneration",
        ),
        "unconditional_to_judge_guard": (
            "unconditional -> updated judge",
            "unconditional_regeneration_to_judge_guard",
        ),
        "risk_only_to_judge_guard": (
            "risk-only -> updated judge",
            "risk_only_to_judge_guard",
        ),
    }
    for name, comparison in report["paired_comparisons"].items():
        label, interval_name = comparison_labels[name]
        interval = comparison_intervals[interval_name]
        lines.append(
            f"| {label} | {fmt_percent(comparison['accuracy_difference'])} | "
            f"[{fmt_percent(interval['lower'])}, {fmt_percent(interval['upper'])}] | "
            f"{comparison['second_only_correct']} | {comparison['first_only_correct']} | "
            f"{fmt_p(comparison['mcnemar_exact_p_value'])} |"
        )
    usage = report["usage"]
    lines.extend(
        [
            "",
            "## Recorded usage",
            "",
            f"- Unconditional regeneration: {usage['unconditional_generation']['logical_calls']} generation calls and {usage['unconditional_generation']['total_tokens']:,} generation tokens.",
            f"- Detector-gated generation: {usage['detector_gated_generation']['logical_calls']} generation calls and {usage['detector_gated_generation']['total_tokens']:,} generation tokens.",
            f"- Recorded detector plus full candidate pipeline: {usage['recorded_detector_plus_full_candidate_pipeline']['provider_reported_total_tokens']:,} provider-reported tokens (includes detection, candidate verification, and acceptance judging).",
            "",
            "## Interpretation",
            "",
            "- Unconditional regeneration is the strongest accuracy baseline in this cohort. This shows that much of the gain is attributable to replacing the original Qwen-generated solution with the stronger OpenAI generator, not uniquely to StepGuard.",
            "- Detector gating saves 185 of 400 regeneration calls while retaining most of the unconditional accuracy gain, but it misses a net 19 corrections among detector-negative traces.",
            "- Updated-judge acceptance reduces correct-to-wrong regressions from 16 under unconditional replacement to 1, but it rejects many beneficial candidates and therefore gives up substantial final accuracy.",
            "- The defensible contribution is a measured accuracy--coverage--regression trade-off. These results do not support claiming that the current regression-aware policy is the best accuracy policy or the most token-efficient strategy.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze the ProcessBench MATH unconditional-regeneration control"
    )
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    report = build_report(config)
    output_dir = resolve_path(str(config["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output_dir / "unconditional_regeneration_control_report.json", report)
    markdown = markdown_report(report)
    (output_dir / "unconditional_regeneration_control_report.md").write_text(
        markdown, encoding="utf-8"
    )
    print(markdown)
    print(f"Reports written to {output_dir}")


if __name__ == "__main__":
    main()
