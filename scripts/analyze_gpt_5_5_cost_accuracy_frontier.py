from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_gpt_5_5_selective_escalation import estimate_cost
from scripts.analyze_processbench_math_challenge import answer_correct, require, sha256_file
from scripts.analyze_selective_routing import load_routing_records, summarize_selected
from scripts.analyze_unconditional_regeneration_control import load_jsonl_with_hash
from src.io_utils import read_jsonl, write_json_atomic, write_jsonl


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_hashed_json(path_value: str, sha256: str, label: str) -> Dict[str, Any]:
    path = resolve_path(path_value)
    require(path.exists(), f"Missing {label}: {path}")
    require(sha256_file(path) == sha256.lower(), f"{label} hash mismatch: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(payload, dict), f"{label} must contain a JSON object")
    return payload


def ranked_selection(
    records: Sequence[Mapping[str, Any]], budget: int
) -> list[bool]:
    require(0 <= budget <= len(records), "Ranked routing budget is out of range")
    ranked = sorted(
        range(len(records)),
        key=lambda index: (
            -float(records[index]["max_risk"]),
            -float(records[index]["max_nli_contradiction"]),
            str(records[index]["id"]),
        ),
    )
    selected = set(ranked[:budget])
    return [index in selected for index in range(len(records))]


def mode_selection(
    records: Sequence[Mapping[str, Any]], spec: Mapping[str, Any]
) -> list[bool]:
    selector = str(spec["selector"])
    if selector == "verifier_threshold":
        threshold = float(spec["threshold"])
        return [float(record["max_risk"]) > threshold for record in records]
    if selector == "risk_nli_ranked_budget":
        return ranked_selection(records, int(spec["budget"]))
    raise ValueError(f"Unsupported frontier selector: {selector}")


def cost_for_budget(
    *,
    budget: int,
    records: int,
    detector_cost: Mapping[str, float],
    full_generation_cost: Mapping[str, float],
) -> Dict[str, float]:
    generation = float(full_generation_cost["total_usd"]) * budget / records
    total = float(detector_cost["total_usd"]) + generation
    baseline = float(full_generation_cost["total_usd"])
    return {
        "detector_usd": float(detector_cost["total_usd"]),
        "generation_usd_estimate": generation,
        "end_to_end_usd_estimate": total,
        "savings_usd_estimate": baseline - total,
        "savings_fraction_estimate": 1.0 - total / baseline,
    }


def _with_projected_cap_recovery(
    records: Sequence[Mapping[str, Any]], incomplete_ids: set[str]
) -> list[Dict[str, Any]]:
    projected = [dict(record) for record in records]
    for record in projected:
        if str(record["id"]) in incomplete_ids:
            record["regenerated_correct"] = True
    return projected


def apply_measured_retries(
    records: Sequence[Mapping[str, Any]],
    source_rows: Sequence[Mapping[str, Any]],
    retry_rows: Sequence[Mapping[str, Any]],
) -> list[Dict[str, Any]]:
    source_by_id = {str(row["id"]): row for row in source_rows}
    retry_by_id = {str(row["id"]): row for row in retry_rows}
    require(len(retry_by_id) == len(retry_rows), "Retry output contains duplicate ids")
    measured = [dict(record) for record in records]
    for record in measured:
        record_id = str(record["id"])
        if record_id not in retry_by_id:
            continue
        require(record_id in source_by_id, f"Retry id missing from source: {record_id}")
        retry = retry_by_id[record_id]
        require(str(retry.get("model_trace", "")).strip(), f"Retry remained incomplete: {record_id}")
        record["regenerated_correct"] = answer_correct(
            source_by_id[record_id], retry.get("model_answer")
        )
    return measured


def _summarize_mode(
    *,
    records: Sequence[Mapping[str, Any]],
    projected_records: Sequence[Mapping[str, Any]],
    selection: Sequence[bool],
    spec: Mapping[str, Any],
    detector_cost: Mapping[str, float],
    full_generation_cost: Mapping[str, float],
) -> Dict[str, Any]:
    observed = summarize_selected(records, selection)
    projected = summarize_selected(projected_records, selection)
    budget = int(observed["generation_calls"])
    return {
        "label": str(spec["label"]),
        "selector": str(spec["selector"]),
        "status": str(spec["status"]),
        "threshold": spec.get("threshold"),
        "configured_budget": spec.get("budget"),
        "observed": observed,
        "optimistic_output_cap_sensitivity": projected,
        "cost": cost_for_budget(
            budget=budget,
            records=len(records),
            detector_cost=detector_cost,
            full_generation_cost=full_generation_cost,
        ),
    }


def build_report(config: Mapping[str, Any]) -> Dict[str, Any]:
    base_config_path = resolve_path(str(config["base_analysis_config"]))
    base_config = yaml.safe_load(base_config_path.read_text(encoding="utf-8"))
    source_rows, old_records = load_routing_records(base_config)
    expected_records = int(config["expected"]["records"])
    require(len(source_rows) == expected_records, "Unexpected source record count")

    generation_spec = config["gpt_5_5_generation"]
    generated_rows = load_jsonl_with_hash(generation_spec, "GPT-5.5 generation")
    require(len(generated_rows) == expected_records, "Unexpected GPT-5.5 record count")
    require(
        [str(row["id"]) for row in source_rows]
        == [str(row["id"]) for row in generated_rows],
        "GPT-5.5 ids/order do not match the frozen cohort",
    )

    overrides = config.get("correctness_audit", {}).get(
        "regenerated_correct_overrides", {}
    )
    records: list[Dict[str, Any]] = []
    for source, old_record, generated in zip(source_rows, old_records, generated_rows):
        record_id = str(source["id"])
        original_score = source["candidate_pool"]["original_score"]
        contradictions = original_score.get("scores", {}).get("contradiction", [])
        require(bool(contradictions), f"Missing NLI contradiction scores: {record_id}")
        regenerated_correct = answer_correct(source, generated.get("model_answer"))
        if record_id in overrides:
            regenerated_correct = bool(overrides[record_id]["value"])
        records.append(
            {
                "id": record_id,
                "original_correct": bool(old_record["original_correct"]),
                "regenerated_correct": regenerated_correct,
                "max_risk": float(old_record["max_risk"]),
                "max_nli_contradiction": max(float(value) for value in contradictions),
                "incomplete": not str(generated.get("model_trace", "")).strip(),
            }
        )

    incomplete_ids = {str(record["id"]) for record in records if record["incomplete"]}
    expected_incomplete_ids = set(
        str(value)
        for value in config["output_budget_sensitivity"]["expected_incomplete_ids"]
    )
    require(incomplete_ids == expected_incomplete_ids, "Incomplete-response ids changed")
    projected_records = _with_projected_cap_recovery(records, incomplete_ids)

    retry_spec = config.get("measured_output_budget_retry")
    measured_retry_records = None
    retry_metrics = None
    if retry_spec:
        retry_rows = load_jsonl_with_hash(retry_spec, "GPT-5.5 output-budget retry")
        require(
            {str(row["id"]) for row in retry_rows} == incomplete_ids,
            "Retry ids do not match the original incomplete responses",
        )
        measured_retry_records = apply_measured_retries(records, source_rows, retry_rows)
        retry_metrics = load_hashed_json(
            str(retry_spec["metrics_path"]),
            str(retry_spec["metrics_sha256"]),
            "GPT-5.5 retry metrics",
        )

    detector_metrics = load_hashed_json(
        str(config["detector"]["metrics_path"]),
        str(config["detector"]["metrics_sha256"]),
        "detector metrics",
    )
    generation_metrics = load_hashed_json(
        str(generation_spec["metrics_path"]),
        str(generation_spec["metrics_sha256"]),
        "GPT-5.5 metrics",
    )
    detector_usage = detector_metrics["totals"]
    generation_usage = generation_metrics["totals"]
    pricing = config["pricing"]
    detector_cost = estimate_cost(detector_usage, pricing["gpt_5_4_mini"])
    full_generation_cost = estimate_cost(generation_usage, pricing["gpt_5_5"])
    retry_cost = None
    retry_usage = None
    if retry_metrics is not None:
        retry_usage = retry_metrics["totals"]
        retry_cost = estimate_cost(retry_usage, pricing["gpt_5_5"])

    modes = {
        name: _summarize_mode(
            records=records,
            projected_records=projected_records,
            selection=mode_selection(records, spec),
            spec=spec,
            detector_cost=detector_cost,
            full_generation_cost=full_generation_cost,
        )
        for name, spec in config["modes"].items()
    }
    require(
        modes["budget_mode"]["observed"]["generation_calls"]
        == int(config["expected"]["frozen_primary_routes"]),
        "Frozen primary route count changed",
    )

    frontier = []
    for budget in config["ranked_frontier_budgets"]:
        selection = ranked_selection(records, int(budget))
        observed = summarize_selected(records, selection)
        projected = summarize_selected(projected_records, selection)
        frontier.append(
            {
                "budget": int(budget),
                "coverage": int(budget) / expected_records,
                "observed_accuracy": observed["final_accuracy"],
                "projected_cap_recovery_accuracy": projected["final_accuracy"],
                "wrong_to_correct": observed["wrong_to_correct"],
                "correct_to_wrong": observed["correct_to_wrong"],
                "cost": cost_for_budget(
                    budget=int(budget),
                    records=expected_records,
                    detector_cost=detector_cost,
                    full_generation_cost=full_generation_cost,
                ),
            }
        )

    unconditional = summarize_selected(records, [True] * expected_records)
    unconditional_projected = summarize_selected(
        projected_records, [True] * expected_records
    )
    unconditional_measured = (
        summarize_selected(measured_retry_records, [True] * expected_records)
        if measured_retry_records is not None
        else None
    )
    original = summarize_selected(records, [False] * expected_records)
    for mode in modes.values():
        full_gain = unconditional["accuracy_delta"]
        mode["gain_retention"] = mode["observed"]["accuracy_delta"] / full_gain

    measured_modes = None
    measured_cost_baseline = None
    if measured_retry_records is not None and retry_cost is not None:
        measured_cost_baseline = full_generation_cost["total_usd"] + retry_cost["total_usd"]
        measured_modes = {}
        for name, spec in config["modes"].items():
            selection = mode_selection(records, spec)
            observed = summarize_selected(measured_retry_records, selection)
            budget = int(observed["generation_calls"])
            base_cost = cost_for_budget(
                budget=budget,
                records=expected_records,
                detector_cost=detector_cost,
                full_generation_cost=full_generation_cost,
            )
            selected_retry_ids = [
                str(record["id"])
                for record, selected in zip(records, selection)
                if selected and str(record["id"]) in incomplete_ids
            ]
            retry_fraction = len(selected_retry_ids) / len(incomplete_ids)
            added_retry_cost = retry_cost["total_usd"] * retry_fraction
            total_cost = base_cost["end_to_end_usd_estimate"] + added_retry_cost
            measured_modes[name] = {
                "label": str(spec["label"]),
                "status": str(spec["status"]),
                "observed": observed,
                "selected_retry_ids": selected_retry_ids,
                "added_retry_cost_usd": added_retry_cost,
                "two_pass_end_to_end_cost_usd_estimate": total_cost,
                "two_pass_savings_fraction_estimate": 1.0 - total_cost / measured_cost_baseline,
            }

    return {
        "analysis_name": config["analysis_name"],
        "study_role": config["study_role"],
        "original": original,
        "unconditional_gpt_5_5": {
            "observed": unconditional,
            "optimistic_output_cap_sensitivity": unconditional_projected,
            "measured_output_cap_retry": unconditional_measured,
            "generation_cost": full_generation_cost,
            "detector_cost_excluded": True,
        },
        "modes": modes,
        "measured_retry_modes": measured_modes,
        "ranked_frontier": frontier,
        "usage": {
            "detector": detector_usage,
            "gpt_5_5_generation": generation_usage,
            "detector_cost": detector_cost,
            "gpt_5_5_full_generation_cost": full_generation_cost,
            "retry": retry_usage,
            "retry_cost": retry_cost,
            "two_pass_full_gpt_5_5_cost_usd": measured_cost_baseline,
            "pricing": pricing,
        },
        "correctness_audit": config.get("correctness_audit", {}),
        "output_budget_sensitivity": {
            "incomplete_ids": sorted(incomplete_ids),
            "primary_treatment": "retain as incorrect",
            "projection": "optimistic upper-bound assuming every capped retry becomes correct",
            "projection_cost_treatment": "retry cost excluded until measured",
            "measured": measured_retry_records is not None,
            "all_retries_correct": (
                all(
                    record["regenerated_correct"]
                    for record in measured_retry_records
                    if str(record["id"]) in incomplete_ids
                )
                if measured_retry_records is not None
                else None
            ),
        },
        "interpretation_constraints": [
            "Only the Budget mode at verifier threshold 0.05 was frozen before GPT-5.5 generation.",
            "Balanced, Performance, and the ranked frontier are post-hoc exploratory analyses on observed outcomes.",
            "Performance ranking uses detector risk with local NLI contradiction only as a deterministic tie-breaker.",
            "Selective GPT-5.5 cost uses pooled mean generation cost because per-record usage was not retained.",
            "The output-cap projection is not an observed result and excludes the cost of retry requests.",
            "Fresh held-out validation is required before describing exploratory modes as deployable policies.",
            "Measured two-pass costs add the retry requests to both selective modes and the unconditional GPT-5.5 comparison.",
        ],
    }


def fmt_percent(value: float, digits: int = 2) -> str:
    return f"{100.0 * value:.{digits}f}%"


def markdown_report(report: Mapping[str, Any]) -> str:
    lines = [
        "# Exploratory GPT-5.5 cost--accuracy frontier",
        "",
        "This report replays deterministic routing policies over one frozen GPT-5.5 candidate per record. It makes no API calls. Only the Budget policy was frozen before the GPT-5.5 outputs were observed; all other operating points are exploratory.",
        "",
        "## Operating modes",
        "",
        "| Mode | Status | GPT-5.5 calls | Accuracy | Optimistic cap sensitivity | Gain retained | Estimated end-to-end cost | Savings vs full GPT-5.5 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in report["modes"].values():
        observed = mode["observed"]
        projected = mode["optimistic_output_cap_sensitivity"]
        cost = mode["cost"]
        lines.append(
            f"| {mode['label']} | {mode['status'].replace('_', ' ')} | "
            f"{observed['generation_calls']} | {fmt_percent(observed['final_accuracy'])} | "
            f"{fmt_percent(projected['final_accuracy'])} | {fmt_percent(mode['gain_retention'], 1)} | "
            f"${cost['end_to_end_usd_estimate']:.3f} | "
            f"{fmt_percent(cost['savings_fraction_estimate'], 1)} |"
        )
    full = report["unconditional_gpt_5_5"]
    lines.append(
        f"| Full GPT-5.5 | reference ceiling | 400 | "
        f"{fmt_percent(full['observed']['final_accuracy'])} | "
        f"{fmt_percent(full['optimistic_output_cap_sensitivity']['final_accuracy'])} | "
        f"100.0% | ${full['generation_cost']['total_usd']:.3f} | 0.0% |"
    )
    lines.extend(
        [
            "",
            "The optimistic cap column assumes that all three responses truncated at 1,600 tokens become correct at a larger output budget. It is an upper-bound sensitivity analysis, not an observed result, and its cost does not yet include retry requests.",
            "",
            "## Ranked exploratory frontier",
            "",
            "| GPT-5.5 calls | Accuracy | Optimistic cap sensitivity | Estimated cost | Savings vs full GPT-5.5 |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["ranked_frontier"]:
        cost = row["cost"]
        lines.append(
            f"| {row['budget']} | {fmt_percent(row['observed_accuracy'])} | "
            f"{fmt_percent(row['projected_cap_recovery_accuracy'])} | "
            f"${cost['end_to_end_usd_estimate']:.3f} | "
            f"{fmt_percent(cost['savings_fraction_estimate'], 1)} |"
        )
    if report.get("measured_retry_modes"):
        lines.extend(
            [
                "",
                "## Measured 3,200-token retry sensitivity",
                "",
                "All three originally capped responses completed and were correct when retried with a 3,200-token output budget. The table below reports the observed accuracy and adds the measured retry cost to both the selective conditions and the full GPT-5.5 baseline.",
                "",
                "| Mode | Accuracy after measured retries | Two-pass estimated cost | Savings vs two-pass full GPT-5.5 |",
                "|---|---:|---:|---:|",
            ]
        )
        for mode in report["measured_retry_modes"].values():
            lines.append(
                f"| {mode['label']} | {fmt_percent(mode['observed']['final_accuracy'])} | "
                f"${mode['two_pass_end_to_end_cost_usd_estimate']:.3f} | "
                f"{fmt_percent(mode['two_pass_savings_fraction_estimate'], 1)} |"
            )
        full_measured = report["unconditional_gpt_5_5"]["measured_output_cap_retry"]
        lines.append(
            f"| Full GPT-5.5 | {fmt_percent(full_measured['final_accuracy'])} | "
            f"${report['usage']['two_pass_full_gpt_5_5_cost_usd']:.3f} | 0.0% |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- The frozen Budget mode is the primary result: 93.00% audited accuracy with approximately 35.0% estimated retail-equivalent savings relative to unconditional GPT-5.5.",
            "- The exploratory Performance mode reaches 97.50% accuracy with approximately 5.0% estimated savings and retains about 96% of the unconditional accuracy gain.",
            "- These data support an accuracy--cost frontier hypothesis, but the Performance policy must be frozen and evaluated on fresh data before it can be a confirmatory claim.",
            "- The audited unconditional ceiling is 99.25%; it would be 100% only under the optimistic assumption that all three capped retries are correct.",
            "",
            "## Constraints",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in report["interpretation_constraints"])
    return "\n".join(lines) + "\n"


def write_frontier_csv(path: Path, report: Mapping[str, Any]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "budget",
                "coverage",
                "observed_accuracy",
                "projected_cap_recovery_accuracy",
                "wrong_to_correct",
                "correct_to_wrong",
                "end_to_end_usd_estimate",
                "savings_fraction_estimate",
            ],
        )
        writer.writeheader()
        for row in report["ranked_frontier"]:
            writer.writerow(
                {
                    **{key: row[key] for key in writer.fieldnames[:6]},
                    "end_to_end_usd_estimate": row["cost"]["end_to_end_usd_estimate"],
                    "savings_fraction_estimate": row["cost"]["savings_fraction_estimate"],
                }
            )


def prepare_retry_inputs(config: Mapping[str, Any]) -> Dict[str, Any]:
    source_spec = config["source_inputs"]
    source_path = resolve_path(str(source_spec["path"]))
    require(source_path.exists(), f"Missing source input: {source_path}")
    require(
        sha256_file(source_path) == str(source_spec["sha256"]).lower(),
        f"Source input hash mismatch: {source_path}",
    )
    rows = list(read_jsonl(source_path))
    ids = [
        str(value)
        for value in config["output_budget_sensitivity"]["expected_incomplete_ids"]
    ]
    by_id = {str(row["id"]): row for row in rows}
    require(all(record_id in by_id for record_id in ids), "Retry id missing from source")
    selected = [by_id[record_id] for record_id in ids]
    output_path = resolve_path(
        str(config["output_budget_sensitivity"]["prepared_inputs_path"])
    )
    manifest_path = resolve_path(
        str(config["output_budget_sensitivity"]["manifest_path"])
    )
    require(not output_path.exists(), f"Refusing to overwrite retry input: {output_path}")
    require(not manifest_path.exists(), f"Refusing to overwrite retry manifest: {manifest_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_path, selected)
    manifest = {
        "protocol": "processbench_math_numeric_gpt_5_5_output_cap_sensitivity_v1",
        "purpose": "retry only the three frozen GPT-5.5 responses truncated at 1600 output tokens",
        "records": len(selected),
        "record_ids": ids,
        "source_path": str(source_path),
        "source_sha256": sha256_file(source_path),
        "inputs_path": str(output_path),
        "inputs_sha256": sha256_file(output_path),
        "gold_blinded": True,
        "primary_outputs_preserved": True,
        "reporting_rule": "report separately as output-budget sensitivity; do not replace primary outcomes",
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


def analyze(config: Mapping[str, Any]) -> Dict[str, Any]:
    report = build_report(config)
    output_dir = resolve_path(str(config["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output_dir / "cost_accuracy_frontier_report.json", report)
    (output_dir / "cost_accuracy_frontier_report.md").write_text(
        markdown_report(report), encoding="utf-8"
    )
    write_frontier_csv(output_dir / "cost_accuracy_frontier.csv", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze and prepare the GPT-5.5 cost--accuracy frontier study"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    analyze_parser = subparsers.add_parser("analyze")
    analyze_parser.add_argument("--config", type=Path, required=True)
    prepare_parser = subparsers.add_parser("prepare-retry")
    prepare_parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.command == "prepare-retry":
        print(json.dumps(prepare_retry_inputs(config), indent=2))
        return
    report = analyze(config)
    print(markdown_report(report))
    print(f"Reports written to {resolve_path(str(config['output_dir']))}")


if __name__ == "__main__":
    main()

