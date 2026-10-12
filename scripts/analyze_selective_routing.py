from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_processbench_math_challenge import (
    answer_correct,
    apply_policy_rows,
    load_pool,
    require,
)
from scripts.analyze_unconditional_regeneration_control import (
    load_jsonl_with_hash,
    summarize_outcomes,
)
from src.io_utils import write_json_atomic


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def make_outcome(record_id: str, original_correct: bool, final_correct: bool) -> Dict[str, Any]:
    return {
        "id": record_id,
        "original_correct": original_correct,
        "final_correct": final_correct,
    }


def exact_random_net_distribution(
    *, corrections: int, regressions: int, neutral: int, budget: int
) -> Dict[int, float]:
    """Distribution of net answer gains under uniform sampling without replacement."""

    population = corrections + regressions + neutral
    require(0 <= budget <= population, "Random-routing budget is out of range")
    denominator = math.comb(population, budget)
    probabilities: dict[int, int] = defaultdict(int)
    min_corrections = max(0, budget - regressions - neutral)
    max_corrections = min(corrections, budget)
    for selected_corrections in range(min_corrections, max_corrections + 1):
        min_regressions = max(0, budget - selected_corrections - neutral)
        max_regressions = min(regressions, budget - selected_corrections)
        for selected_regressions in range(min_regressions, max_regressions + 1):
            selected_neutral = budget - selected_corrections - selected_regressions
            ways = (
                math.comb(corrections, selected_corrections)
                * math.comb(regressions, selected_regressions)
                * math.comb(neutral, selected_neutral)
            )
            probabilities[selected_corrections - selected_regressions] += ways
    return {net: ways / denominator for net, ways in sorted(probabilities.items())}


def discrete_interval(
    distribution: Mapping[int, float], confidence_level: float
) -> Dict[str, int]:
    require(0.0 < confidence_level < 1.0, "Confidence level must be between zero and one")
    alpha = 1.0 - confidence_level
    cumulative = 0.0
    lower = min(distribution)
    upper = max(distribution)
    for value, probability in sorted(distribution.items()):
        cumulative += probability
        if cumulative >= alpha / 2.0:
            lower = value
            break
    cumulative = 0.0
    for value, probability in sorted(distribution.items()):
        cumulative += probability
        if cumulative >= 1.0 - alpha / 2.0:
            upper = value
            break
    return {"lower": lower, "upper": upper}


def summarize_selected(records: Sequence[Mapping[str, Any]], selected: Sequence[bool]) -> Dict[str, Any]:
    require(len(records) == len(selected), "Selection mask length mismatch")
    outcomes = [
        make_outcome(
            str(record["id"]),
            bool(record["original_correct"]),
            bool(record["regenerated_correct"] if is_selected else record["original_correct"]),
        )
        for record, is_selected in zip(records, selected)
    ]
    summary = summarize_outcomes(outcomes)
    summary["generation_calls"] = sum(bool(value) for value in selected)
    return summary


def threshold_budget_curve(
    records: Sequence[Mapping[str, Any]], thresholds: Sequence[float]
) -> list[Dict[str, Any]]:
    original_correct = sum(bool(record["original_correct"]) for record in records)
    total_corrections = sum(int(record["transition"]) == 1 for record in records)
    total_regressions = sum(int(record["transition"]) == -1 for record in records)
    population = len(records)
    rows = []
    for threshold in thresholds:
        selected = [float(record["max_risk"]) > float(threshold) for record in records]
        summary = summarize_selected(records, selected)
        budget = int(summary["generation_calls"])
        expected_random_net = budget * (total_corrections - total_regressions) / population
        oracle_net = min(budget, total_corrections) - max(
            0, budget - total_corrections - (population - total_corrections - total_regressions)
        )
        rows.append(
            {
                "threshold": float(threshold),
                "generation_calls": budget,
                "generation_coverage": budget / population,
                "final_accuracy": summary["final_accuracy"],
                "accuracy_delta": summary["accuracy_delta"],
                "wrong_to_correct": summary["wrong_to_correct"],
                "correct_to_wrong": summary["correct_to_wrong"],
                "net_gain": summary["final_correct"] - summary["original_correct"],
                "random_expected_accuracy": (original_correct + expected_random_net) / population,
                "oracle_routing_accuracy": (original_correct + oracle_net) / population,
            }
        )
    return rows


def policy_decomposition(
    source_rows: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
    acceptance: Mapping[str, Any],
) -> Dict[str, Any]:
    unconditional = summarize_selected(records, [True] * len(records))
    detector_gated = summarize_selected(
        records, [bool(record["detector_selected"]) for record in records]
    )
    policies = {
        policy: summarize_outcomes(apply_policy_rows(source_rows, policy, acceptance))
        for policy in ("risk_only", "judge_guard", "oracle_guard")
    }
    methods = {
        "unconditional_regeneration": unconditional,
        "detector_gated_replace": detector_gated,
        **policies,
    }
    available_corrections = int(unconditional["wrong_to_correct"])
    available_regressions = int(unconditional["correct_to_wrong"])
    detector_corrections = int(detector_gated["wrong_to_correct"])
    detector_regressions = int(detector_gated["correct_to_wrong"])
    risk_corrections = int(policies["risk_only"]["wrong_to_correct"])
    risk_regressions = int(policies["risk_only"]["correct_to_wrong"])
    judge_corrections = int(policies["judge_guard"]["wrong_to_correct"])
    judge_regressions = int(policies["judge_guard"]["correct_to_wrong"])
    return {
        "methods": methods,
        "stage_retention": {
            "detector_vs_unconditional": {
                "correction_retention": detector_corrections / available_corrections,
                "regression_exposure": detector_regressions / available_regressions,
            },
            "risk_gate_vs_detector": {
                "correction_retention": risk_corrections / detector_corrections,
                "regression_retention": risk_regressions / detector_regressions,
            },
            "judge_guard_vs_risk_gate": {
                "correction_retention": judge_corrections / risk_corrections,
                "regression_retention": judge_regressions / risk_regressions,
                "regression_removal": 1.0 - judge_regressions / risk_regressions,
            },
            "judge_guard_vs_detector": {
                "correction_retention": judge_corrections / detector_corrections,
                "regression_removal": 1.0 - judge_regressions / detector_regressions,
            },
        },
    }


def load_routing_records(base_config: Mapping[str, Any]) -> tuple[list[Dict[str, Any]], list[Dict[str, Any]]]:
    pool_spec = base_config["full_regeneration_candidate_pool"]
    source_rows = load_pool(
        resolve_path(str(pool_spec["path"])),
        str(pool_spec["sha256"]),
        "full_regeneration",
    )
    completion_rows = load_jsonl_with_hash(
        base_config["untriggered_completion"], "untriggered completion"
    )
    completion_by_id = {str(row["id"]): row for row in completion_rows}
    records = []
    for source in source_rows:
        record_id = str(source["id"])
        proposals = source["candidate_pool"].get("proposals", [])
        if proposals:
            regenerated_answer = proposals[0].get("candidate_answer")
        else:
            require(record_id in completion_by_id, f"Missing unconditional candidate: {record_id}")
            regenerated_answer = completion_by_id[record_id].get("model_answer")
        original_correct = answer_correct(source, source.get("model_answer"))
        regenerated_correct = answer_correct(source, regenerated_answer)
        risks = source["candidate_pool"]["original_score"].get("risks", [])
        require(bool(risks), f"Missing frozen risk scores: {record_id}")
        records.append(
            {
                "id": record_id,
                "original_correct": original_correct,
                "regenerated_correct": regenerated_correct,
                "transition": int(regenerated_correct) - int(original_correct),
                "max_risk": max(float(value) for value in risks),
                "detector_selected": bool(proposals),
            }
        )
    require(
        set(completion_by_id)
        == {str(row["id"]) for row in source_rows if not row["candidate_pool"].get("proposals")},
        "Completion ids are not exactly the detector-negative complement",
    )
    return source_rows, records


def build_report(config: Mapping[str, Any]) -> tuple[Dict[str, Any], list[Dict[str, Any]]]:
    base_config_path = resolve_path(str(config["base_analysis_config"]))
    require(base_config_path.exists(), f"Missing base analysis config: {base_config_path}")
    base_config = yaml.safe_load(base_config_path.read_text(encoding="utf-8"))
    source_rows, records = load_routing_records(base_config)
    expected = base_config["expected"]
    require(len(records) == int(expected["records"]), "Unexpected record count")

    corrections = sum(int(record["transition"]) == 1 for record in records)
    regressions = sum(int(record["transition"]) == -1 for record in records)
    neutral = len(records) - corrections - regressions
    budget = int(config["random_routing"]["budget"])
    selected_mask = [bool(record["detector_selected"]) for record in records]
    require(sum(selected_mask) == budget, "Frozen detector budget differs from configured random budget")
    detector_summary = summarize_selected(records, selected_mask)
    detector_net = int(detector_summary["wrong_to_correct"] - detector_summary["correct_to_wrong"])
    distribution = exact_random_net_distribution(
        corrections=corrections,
        regressions=regressions,
        neutral=neutral,
        budget=budget,
    )
    confidence_level = float(config["random_routing"]["confidence_level"])
    net_interval = discrete_interval(distribution, confidence_level)
    original_correct = int(detector_summary["original_correct"])
    expected_net = budget * (corrections - regressions) / len(records)
    random_control = {
        "population": {
            "records": len(records),
            "available_corrections": corrections,
            "available_regressions": regressions,
            "neutral_replacements": neutral,
        },
        "budget": budget,
        "detector": detector_summary,
        "detector_net_gain": detector_net,
        "random_expected": {
            "wrong_to_correct": budget * corrections / len(records),
            "correct_to_wrong": budget * regressions / len(records),
            "net_gain": expected_net,
            "final_accuracy": (original_correct + expected_net) / len(records),
        },
        "random_central_interval": {
            "confidence_level": confidence_level,
            "net_gain": net_interval,
            "final_accuracy": {
                "lower": (original_correct + net_interval["lower"]) / len(records),
                "upper": (original_correct + net_interval["upper"]) / len(records),
            },
        },
        "exact_one_sided_p_value": sum(
            probability for net, probability in distribution.items() if net >= detector_net
        ),
        "accuracy_advantage_over_random_expectation": (
            detector_summary["final_accuracy"]
            - (original_correct + expected_net) / len(records)
        ),
    }

    selected_wrong = sum(
        selected and not bool(record["original_correct"])
        for record, selected in zip(records, selected_mask)
    )
    selected_correct = budget - selected_wrong
    total_wrong = len(records) - original_correct
    targeting = {
        "selected_originally_wrong": selected_wrong,
        "selected_originally_correct": selected_correct,
        "unselected_originally_wrong": total_wrong - selected_wrong,
        "unselected_originally_correct": original_correct - selected_correct,
        "selected_wrong_rate": selected_wrong / budget,
        "unselected_wrong_rate": (total_wrong - selected_wrong) / (len(records) - budget),
        "wrong_answer_recall": selected_wrong / total_wrong,
    }

    curve_cfg = config["budget_curve"]
    step = float(curve_cfg["threshold_step"])
    count = round((float(curve_cfg["threshold_max"]) - float(curve_cfg["threshold_min"])) / step)
    thresholds = [float(curve_cfg["threshold_min"]) + index * step for index in range(count + 1)]
    selected_threshold = float(curve_cfg["selected_threshold"])
    thresholds.append(selected_threshold)
    thresholds = sorted(set(round(value, 10) for value in thresholds))
    curve = threshold_budget_curve(records, thresholds)
    selected_curve = next(row for row in curve if row["threshold"] == selected_threshold)
    require(
        selected_curve["generation_calls"] == budget,
        "Configured selected threshold does not reproduce the frozen generation budget",
    )
    decomposition = policy_decomposition(
        source_rows, records, base_config["acceptance"]
    )
    report = {
        "analysis_name": config["analysis_name"],
        "protocol_role": config["protocol_role"],
        "source_config": str(base_config_path.relative_to(PROJECT_ROOT)),
        "same_budget_random_routing": random_control,
        "detector_targeting": targeting,
        "budget_curve": {
            "status": "post_hoc_descriptive_threshold_sweep",
            "selected_threshold": selected_threshold,
            "selected_point": selected_curve,
            "rows": curve,
        },
        "correction_regression_decomposition": decomposition,
        "interpretation_constraints": [
            "The random-routing test is an exact finite-population control over the frozen regeneration outcomes.",
            "The threshold curve is post-hoc and descriptive; it must not be presented as held-out threshold selection.",
            "The oracle policy uses gold correctness and is diagnostic only.",
            "All analyses reuse frozen candidates, so they add no API calls and do not measure decoding variance.",
        ],
    }
    return report, curve


def fmt_percent(value: float, digits: int = 1) -> str:
    return f"{100.0 * value:.{digits}f}%"


def fmt_p(value: float) -> str:
    return f"{value:.3e}" if value < 0.0001 else f"{value:.4f}"


def markdown_report(report: Mapping[str, Any]) -> str:
    random_control = report["same_budget_random_routing"]
    detector = random_control["detector"]
    expected = random_control["random_expected"]
    interval = random_control["random_central_interval"]
    targeting = report["detector_targeting"]
    decomposition = report["correction_regression_decomposition"]
    lines = [
        "# Selective routing controls",
        "",
        "This secondary analysis reuses the frozen 400-record ProcessBench MATH cohort and its frozen OpenAI regeneration for every record. It makes no API calls.",
        "",
        "## 1. Same-budget random-routing control",
        "",
        f"The frozen detector routes {random_control['budget']} of 400 records. Uniformly routing the same number has an exact expected final accuracy of {fmt_percent(expected['final_accuracy'], 2)} and a {fmt_percent(interval['confidence_level'], 0)} central interval of [{fmt_percent(interval['final_accuracy']['lower'], 2)}, {fmt_percent(interval['final_accuracy']['upper'], 2)}]. Detector routing reaches {fmt_percent(detector['final_accuracy'], 2)}, an advantage of {fmt_percent(random_control['accuracy_advantage_over_random_expectation'], 2)} over the random expectation (exact one-sided randomization p={fmt_p(random_control['exact_one_sided_p_value'])}).",
        "",
        "| Routing policy | Generation calls | Expected/observed W->C | Expected/observed C->W | Net gain | Final accuracy |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Uniform random | {random_control['budget']} | {expected['wrong_to_correct']:.2f} | {expected['correct_to_wrong']:.2f} | {expected['net_gain']:.2f} | {fmt_percent(expected['final_accuracy'], 2)} |",
        f"| Frozen detector | {random_control['budget']} | {detector['wrong_to_correct']} | {detector['correct_to_wrong']} | {random_control['detector_net_gain']} | {fmt_percent(detector['final_accuracy'], 2)} |",
        "",
        f"The detector selects {targeting['selected_originally_wrong']} of 176 originally wrong answers ({fmt_percent(targeting['wrong_answer_recall'])}) while sending only {targeting['selected_originally_correct']} originally correct answers. Its selected set is {fmt_percent(targeting['selected_wrong_rate'])} wrong, compared with {fmt_percent(targeting['unselected_wrong_rate'])} among unselected records.",
        "",
        "## 2. Accuracy versus generation budget",
        "",
        "The accompanying curve varies the frozen detector threshold and compares its observed accuracy--coverage path with the exact random-routing expectation at the same number of regeneration calls. This sweep is post-hoc and descriptive, not a newly tuned confirmatory result.",
        "",
        "![Accuracy versus regeneration budget](routing_budget_curve.png)",
        "",
        "## 3. Correction and regression retention",
        "",
        "| Stage/policy | W->C | C->W | Net gain | Final accuracy |",
        "|---|---:|---:|---:|---:|",
    ]
    labels = {
        "unconditional_regeneration": "Unconditional regeneration",
        "detector_gated_replace": "Detector-gated replacement",
        "risk_only": "Risk-Only acceptance",
        "judge_guard": "Updated Judge",
        "oracle_guard": "Oracle Guard (diagnostic)",
    }
    for name, label in labels.items():
        method = decomposition["methods"][name]
        lines.append(
            f"| {label} | {method['wrong_to_correct']} | {method['correct_to_wrong']} | "
            f"{method['wrong_to_correct'] - method['correct_to_wrong']} | "
            f"{fmt_percent(method['final_accuracy'], 2)} |"
        )
    stage = decomposition["stage_retention"]
    lines.extend(
        [
            "",
            f"Detector gating retains {fmt_percent(stage['detector_vs_unconditional']['correction_retention'])} of the corrections available from regenerating all 400 records, but it also exposes {fmt_percent(stage['detector_vs_unconditional']['regression_exposure'])} of the unconditional regressions. The Risk-Only gate retains {fmt_percent(stage['risk_gate_vs_detector']['correction_retention'])} of detector-gated corrections and {fmt_percent(stage['risk_gate_vs_detector']['regression_retention'])} of its regressions. The Updated Judge then removes {fmt_percent(stage['judge_guard_vs_risk_gate']['regression_removal'])} of the remaining regressions but retains only {fmt_percent(stage['judge_guard_vs_risk_gate']['correction_retention'])} of the remaining corrections.",
            "",
            "## Paper-safe interpretation",
            "",
            "- The same-budget control isolates routing value from the stronger generator: the detector does substantially better than spending the same 215 regeneration calls uniformly at random.",
            "- The budget curve makes the accuracy--coverage trade-off visible instead of reporting a single operating point.",
            "- The decomposition identifies acceptance, especially judge selectivity, as the present correction bottleneck; regression control succeeds, but at a large correction cost.",
            "- These controls strengthen a selective-intervention claim. They do not show that the current end-to-end pipeline is token-cheaper than unconditional regeneration.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_curve_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields = [
        "threshold",
        "generation_calls",
        "generation_coverage",
        "final_accuracy",
        "accuracy_delta",
        "wrong_to_correct",
        "correct_to_wrong",
        "net_gain",
        "random_expected_accuracy",
        "oracle_routing_accuracy",
    ]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_curve_figure(
    output_dir: Path,
    rows: Sequence[Mapping[str, Any]],
    selected_threshold: float,
    original_accuracy: float,
    unconditional_accuracy: float,
    dpi: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Repeated call budgets arise from quantized verifier probabilities. Retain the
    # best detector accuracy at each observed budget for a legible operating frontier.
    best_by_budget: dict[int, Mapping[str, Any]] = {}
    for row in rows:
        budget = int(row["generation_calls"])
        if budget not in best_by_budget or row["final_accuracy"] > best_by_budget[budget]["final_accuracy"]:
            best_by_budget[budget] = row
    plotted = [best_by_budget[key] for key in sorted(best_by_budget)]
    selected = next(row for row in rows if row["threshold"] == selected_threshold)
    budgets = [int(row["generation_calls"]) for row in plotted]
    figure, axis = plt.subplots(figsize=(6.6, 4.1))
    axis.plot(
        budgets,
        [100.0 * float(row["final_accuracy"]) for row in plotted],
        marker="o",
        markersize=3.2,
        linewidth=1.6,
        label="Detector threshold sweep",
    )
    axis.plot(
        budgets,
        [100.0 * float(row["random_expected_accuracy"]) for row in plotted],
        linestyle="--",
        linewidth=1.5,
        label="Uniform random expectation",
    )
    axis.plot(
        budgets,
        [100.0 * float(row["oracle_routing_accuracy"]) for row in plotted],
        linestyle=":",
        linewidth=1.5,
        label="Oracle routing upper bound",
    )
    axis.scatter(
        [selected["generation_calls"]],
        [100.0 * selected["final_accuracy"]],
        marker="*",
        s=130,
        color="#b22222",
        zorder=5,
        label="Frozen $\\tau=0.05$",
    )
    axis.scatter(
        [400],
        [100.0 * unconditional_accuracy],
        marker="s",
        s=45,
        color="#333333",
        zorder=5,
        label="Regenerate all",
    )
    axis.axhline(
        100.0 * original_accuracy,
        color="#777777",
        linewidth=1.0,
        alpha=0.8,
        label="Original traces",
    )
    axis.set_xlabel("Strong-model regeneration calls (out of 400)")
    axis.set_ylabel("Final-answer accuracy (%)")
    axis.set_xlim(0, 410)
    axis.set_ylim(50, 96)
    axis.grid(True, alpha=0.22)
    axis.legend(fontsize=8, loc="lower right")
    figure.tight_layout()
    figure.savefig(output_dir / "routing_budget_curve.png", dpi=dpi)
    figure.savefig(output_dir / "routing_budget_curve.pdf")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze frozen selective-routing controls for ProcessBench MATH"
    )
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    report, curve = build_report(config)
    output_dir = resolve_path(str(config["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output_dir / "selective_routing_report.json", report)
    (output_dir / "selective_routing_report.md").write_text(
        markdown_report(report), encoding="utf-8"
    )
    write_curve_csv(output_dir / "routing_budget_curve.csv", curve)
    write_curve_figure(
        output_dir,
        curve,
        float(config["budget_curve"]["selected_threshold"]),
        float(
            report["correction_regression_decomposition"]["methods"]
            ["detector_gated_replace"]["original_accuracy"]
        ),
        float(
            report["correction_regression_decomposition"]["methods"]
            ["unconditional_regeneration"]["final_accuracy"]
        ),
        int(config["figure"]["dpi"]),
    )
    print(markdown_report(report))
    print(f"Reports written to {output_dir}")


if __name__ == "__main__":
    main()
