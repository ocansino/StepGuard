from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_processbench_math_challenge import (
    answer_correct,
    require,
    sha256_file,
)
from scripts.analyze_selective_routing import (
    discrete_interval,
    exact_random_net_distribution,
    load_routing_records,
    summarize_selected,
)
from scripts.analyze_unconditional_regeneration_control import (
    load_jsonl_with_hash,
    make_outcome,
    paired_comparison,
    summarize_outcomes,
)
from src.io_utils import write_json_atomic


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def estimate_cost(
    usage: Mapping[str, Any],
    pricing: Mapping[str, Any],
) -> Dict[str, float]:
    input_tokens = float(usage["input_tokens"])
    output_tokens = float(usage["output_tokens"])
    input_cost = input_tokens * float(pricing["input_usd_per_million"]) / 1_000_000
    output_cost = output_tokens * float(pricing["output_usd_per_million"]) / 1_000_000
    return {
        "input_usd": input_cost,
        "output_usd": output_cost,
        "total_usd": input_cost + output_cost,
    }


def scale_usage(
    usage: Mapping[str, Any],
    fraction: float,
) -> Dict[str, float]:
    return {
        key: float(usage[key]) * fraction
        for key in (
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "reasoning_output_tokens",
        )
    }


def random_routing_control(
    records: Sequence[Mapping[str, Any]],
    budget: int,
    confidence_level: float,
) -> Dict[str, Any]:
    corrections = sum(
        not bool(record["original_correct"])
        and bool(record["regenerated_correct"])
        for record in records
    )
    regressions = sum(
        bool(record["original_correct"])
        and not bool(record["regenerated_correct"])
        for record in records
    )
    neutral = len(records) - corrections - regressions
    distribution = exact_random_net_distribution(
        corrections=corrections,
        regressions=regressions,
        neutral=neutral,
        budget=budget,
    )
    interval = discrete_interval(distribution, confidence_level)
    original_correct = sum(bool(record["original_correct"]) for record in records)
    expected_corrections = budget * corrections / len(records)
    expected_regressions = budget * regressions / len(records)
    expected_net = expected_corrections - expected_regressions
    return {
        "population": {
            "records": len(records),
            "available_corrections": corrections,
            "available_regressions": regressions,
            "neutral_replacements": neutral,
        },
        "budget": budget,
        "expected": {
            "wrong_to_correct": expected_corrections,
            "correct_to_wrong": expected_regressions,
            "net_gain": expected_net,
            "final_accuracy": (original_correct + expected_net) / len(records),
        },
        "central_interval": {
            "confidence_level": confidence_level,
            "net_gain": interval,
            "final_accuracy": {
                "lower": (original_correct + interval["lower"]) / len(records),
                "upper": (original_correct + interval["upper"]) / len(records),
            },
        },
        "distribution": distribution,
    }


def load_metrics(spec: Mapping[str, Any]) -> Dict[str, Any]:
    path = resolve_path(str(spec["metrics_path"]))
    require(path.exists(), f"Missing GPT-5.5 metrics: {path}")
    require(
        sha256_file(path) == str(spec["metrics_sha256"]).lower(),
        f"GPT-5.5 metrics hash mismatch: {path}",
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(payload.get("totals"), dict), "Missing GPT-5.5 totals")
    return payload


def build_report(config: Mapping[str, Any]) -> Dict[str, Any]:
    base_path = resolve_path(str(config["base_analysis_config"]))
    base_config = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    source_rows, gpt_5_4_records = load_routing_records(base_config)

    expected_records = int(config["expected"]["records"])
    expected_routes = int(config["expected"]["selective_routes"])
    require(len(source_rows) == expected_records, "Unexpected source record count")

    generation_spec = config["gpt_5_5_generation"]
    generated_rows = load_jsonl_with_hash(generation_spec, "GPT-5.5 generation")
    require(len(generated_rows) == expected_records, "Unexpected GPT-5.5 record count")
    require(
        [str(row["id"]) for row in generated_rows]
        == [str(row["id"]) for row in source_rows],
        "GPT-5.5 ids/order do not match the frozen cohort",
    )
    require(
        all(row.get("model") == generation_spec["model"] for row in generated_rows),
        "GPT-5.5 model mismatch",
    )
    require(
        all(row.get("prompt_id") == generation_spec["prompt_id"] for row in generated_rows),
        "GPT-5.5 prompt mismatch",
    )

    gpt_5_5_records = []
    for source, old_record, generated in zip(
        source_rows,
        gpt_5_4_records,
        generated_rows,
    ):
        record_id = str(source["id"])
        gpt_5_5_records.append(
            {
                "id": record_id,
                "original_correct": bool(old_record["original_correct"]),
                "regenerated_correct": answer_correct(
                    source,
                    generated.get("model_answer"),
                ),
                "detector_selected": bool(old_record["detector_selected"]),
            }
        )

    selection = [bool(record["detector_selected"]) for record in gpt_5_5_records]
    require(sum(selection) == expected_routes, "Unexpected selective route count")

    original_rows = [
        make_outcome(
            str(record["id"]),
            bool(record["original_correct"]),
            bool(record["original_correct"]),
        )
        for record in gpt_5_5_records
    ]
    gpt_5_4_unconditional_rows = [
        make_outcome(
            str(record["id"]),
            bool(record["original_correct"]),
            bool(record["regenerated_correct"]),
        )
        for record in gpt_5_4_records
    ]
    gpt_5_4_selective_rows = [
        make_outcome(
            str(record["id"]),
            bool(record["original_correct"]),
            bool(record["regenerated_correct"])
            if selected
            else bool(record["original_correct"]),
        )
        for record, selected in zip(gpt_5_4_records, selection)
    ]
    gpt_5_5_unconditional_rows = [
        make_outcome(
            str(record["id"]),
            bool(record["original_correct"]),
            bool(record["regenerated_correct"]),
        )
        for record in gpt_5_5_records
    ]
    gpt_5_5_selective_rows = [
        make_outcome(
            str(record["id"]),
            bool(record["original_correct"]),
            bool(record["regenerated_correct"])
            if selected
            else bool(record["original_correct"]),
        )
        for record, selected in zip(gpt_5_5_records, selection)
    ]

    method_rows = {
        "original": original_rows,
        "gpt_5_4_mini_unconditional": gpt_5_4_unconditional_rows,
        "gpt_5_4_mini_selective": gpt_5_4_selective_rows,
        "gpt_5_5_unconditional": gpt_5_5_unconditional_rows,
        "gpt_5_5_selective": gpt_5_5_selective_rows,
    }
    methods = {
        name: summarize_outcomes(rows)
        for name, rows in method_rows.items()
    }
    methods["gpt_5_4_mini_unconditional"]["generation_calls"] = expected_records
    methods["gpt_5_4_mini_selective"]["generation_calls"] = expected_routes
    methods["gpt_5_5_unconditional"]["generation_calls"] = expected_records
    methods["gpt_5_5_selective"]["generation_calls"] = expected_routes
    methods["original"]["generation_calls"] = 0

    paired = {
        "gpt_5_4_mini_unconditional_to_gpt_5_5_selective": paired_comparison(
            gpt_5_4_unconditional_rows,
            gpt_5_5_selective_rows,
        ),
        "gpt_5_4_mini_selective_to_gpt_5_5_selective": paired_comparison(
            gpt_5_4_selective_rows,
            gpt_5_5_selective_rows,
        ),
        "gpt_5_5_selective_to_gpt_5_5_unconditional": paired_comparison(
            gpt_5_5_selective_rows,
            gpt_5_5_unconditional_rows,
        ),
        "gpt_5_4_mini_unconditional_to_gpt_5_5_unconditional": paired_comparison(
            gpt_5_4_unconditional_rows,
            gpt_5_5_unconditional_rows,
        ),
    }

    random_control = random_routing_control(
        gpt_5_5_records,
        expected_routes,
        float(config["random_routing"]["confidence_level"]),
    )
    selective_net = (
        methods["gpt_5_5_selective"]["wrong_to_correct"]
        - methods["gpt_5_5_selective"]["correct_to_wrong"]
    )
    random_control["observed_detector"] = methods["gpt_5_5_selective"]
    random_control["exact_one_sided_p_value"] = sum(
        probability
        for net, probability in random_control.pop("distribution").items()
        if net >= selective_net
    )

    metrics = load_metrics(generation_spec)
    totals = metrics["totals"]
    operation = metrics["operations"]["openai.trace_generation"]
    gpt_5_5_usage = {
        key: int(totals[key])
        for key in (
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "reasoning_output_tokens",
        )
    }
    route_fraction = expected_routes / expected_records
    gpt_5_5_selective_usage = scale_usage(gpt_5_5_usage, route_fraction)

    old_report_path = resolve_path(str(base_config["output_dir"])) / "unconditional_regeneration_control_report.json"
    old_report = json.loads(old_report_path.read_text(encoding="utf-8"))
    old_usage = dict(old_report["usage"]["unconditional_generation"])
    old_usage["reasoning_output_tokens"] = 0

    pricing = config["pricing"]
    usage = {
        "gpt_5_4_mini_unconditional": {
            **old_usage,
            "cost": estimate_cost(old_usage, pricing["gpt_5_4_mini"]),
            "status": "recorded_exact",
        },
        "gpt_5_5_unconditional": {
            **gpt_5_5_usage,
            "cost": estimate_cost(gpt_5_5_usage, pricing["gpt_5_5"]),
            "status": "recorded_exact",
        },
        "gpt_5_5_selective": {
            **gpt_5_5_selective_usage,
            "cost": estimate_cost(gpt_5_5_selective_usage, pricing["gpt_5_5"]),
            "status": "pooled_mean_estimate",
            "estimation": "unconditional aggregate usage multiplied by 215/400 because per-record usage was not retained",
        },
        "pricing": pricing,
    }

    incomplete_ids = [
        str(row["id"])
        for row in generated_rows
        if not str(row.get("model_trace", "")).strip()
    ]
    require(
        len(incomplete_ids) == int(operation["output_token_limit_hits"]),
        "Empty-output count does not match output-limit metrics",
    )
    incomplete_selected = sum(
        record["detector_selected"]
        for record in gpt_5_5_records
        if record["id"] in set(incomplete_ids)
    )

    full_gain = methods["gpt_5_5_unconditional"]["accuracy_delta"]
    selective_gain = methods["gpt_5_5_selective"]["accuracy_delta"]
    return {
        "analysis_name": config["analysis_name"],
        "protocol_role": config["protocol_role"],
        "methods": methods,
        "paired_comparisons": paired,
        "same_budget_random_routing": random_control,
        "routing_efficiency": {
            "calls_avoided": expected_records - expected_routes,
            "call_reduction": 1.0 - route_fraction,
            "gpt_5_5_gain_retention": selective_gain / full_gain,
            "accuracy_gap_to_unconditional_gpt_5_5": (
                methods["gpt_5_5_unconditional"]["final_accuracy"]
                - methods["gpt_5_5_selective"]["final_accuracy"]
            ),
        },
        "usage": usage,
        "output_budget_audit": {
            "configured_max_output_tokens": int(generation_spec["max_output_tokens"]),
            "completed_responses": int(operation["response_statuses"].get("completed", 0)),
            "incomplete_responses": int(operation["response_statuses"].get("incomplete", 0)),
            "output_token_limit_hits": int(operation["output_token_limit_hits"]),
            "incomplete_ids": incomplete_ids,
            "incomplete_selected_routes": incomplete_selected,
            "treatment": "frozen as generated and scored incorrect; no post-hoc replacement",
        },
        "interpretation_constraints": [
            "The selective GPT-5.5 result is an offline subset of the same frozen 400 GPT-5.5 candidates, so candidate variance cannot favor one routing policy.",
            "The 215-record routing mask was frozen before GPT-5.5 generation and was not tuned on GPT-5.5 outcomes.",
            "Selective GPT-5.5 token and retail-cost totals are pooled-mean estimates because per-record API usage was not retained.",
            "Retail-equivalent costs use public list prices; the university organization reported zero spend for this run.",
            "Three output-budget failures are retained as incorrect outcomes rather than rerun after unblinding.",
        ],
    }


def fmt_percent(value: float, digits: int = 2) -> str:
    return f"{100.0 * value:.{digits}f}%"


def markdown_report(report: Mapping[str, Any]) -> str:
    methods = report["methods"]
    routing = report["routing_efficiency"]
    random_control = report["same_budget_random_routing"]
    usage = report["usage"]
    paired = report["paired_comparisons"]
    rows = [
        ("Original heterogeneous traces", "original"),
        ("GPT-5.4-mini selective", "gpt_5_4_mini_selective"),
        ("GPT-5.4-mini unconditional", "gpt_5_4_mini_unconditional"),
        ("GPT-5.5 selective", "gpt_5_5_selective"),
        ("GPT-5.5 unconditional", "gpt_5_5_unconditional"),
    ]
    lines = [
        "# GPT-5.5 selective-escalation analysis",
        "",
        "This analysis reuses one frozen GPT-5.5 candidate per record and applies the previously frozen StepGuard detector mask offline. It makes no additional API calls.",
        "",
        "## Main comparison",
        "",
        "| Method | Generation calls | W->C | C->W | Final accuracy | Delta |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, key in rows:
        method = methods[key]
        lines.append(
            f"| {label} | {method['generation_calls']} | {method['wrong_to_correct']} | "
            f"{method['correct_to_wrong']} | {fmt_percent(method['final_accuracy'])} | "
            f"{fmt_percent(method['accuracy_delta'])} |"
        )
    cross_tier = paired["gpt_5_4_mini_unconditional_to_gpt_5_5_selective"]
    lines.extend(
        [
            "",
            f"Selective GPT-5.5 raises accuracy from 56.00% to {fmt_percent(methods['gpt_5_5_selective']['final_accuracy'])} with no observed regressions. It uses 215 calls, avoids {routing['calls_avoided']} of 400 GPT-5.5 calls ({fmt_percent(routing['call_reduction'])}), and retains {fmt_percent(routing['gpt_5_5_gain_retention'], 1)} of the accuracy gain from unconditional GPT-5.5.",
            "",
            f"It also exceeds unconditional GPT-5.4-mini by {fmt_percent(cross_tier['accuracy_difference'])} while using 185 fewer generation calls (paired exact McNemar p={cross_tier['mcnemar_exact_p_value']:.4g}). This is an exact call-efficiency result and an estimated generation-token efficiency result, not a dollar-cost result, because GPT-5.5 tokens are substantially more expensive.",
            "",
            "## Same-budget random-routing control",
            "",
            f"Uniformly assigning the same 215 GPT-5.5 calls has expected accuracy {fmt_percent(random_control['expected']['final_accuracy'])}, with a {fmt_percent(random_control['central_interval']['confidence_level'], 0)} central interval of [{fmt_percent(random_control['central_interval']['final_accuracy']['lower'])}, {fmt_percent(random_control['central_interval']['final_accuracy']['upper'])}]. Frozen detector routing reaches {fmt_percent(methods['gpt_5_5_selective']['final_accuracy'])} (exact one-sided randomization p={random_control['exact_one_sided_p_value']:.3e}).",
            "",
            "## Usage and retail-equivalent cost",
            "",
            "| Generation condition | Input tokens | Output tokens | Total tokens | Retail-equivalent cost | Status |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for label, key in (
        ("GPT-5.4-mini unconditional", "gpt_5_4_mini_unconditional"),
        ("GPT-5.5 selective", "gpt_5_5_selective"),
        ("GPT-5.5 unconditional", "gpt_5_5_unconditional"),
    ):
        item = usage[key]
        lines.append(
            f"| {label} | {item['input_tokens']:.0f} | {item['output_tokens']:.0f} | "
            f"{item['total_tokens']:.0f} | ${item['cost']['total_usd']:.3f} | "
            f"{item['status'].replace('_', ' ')} |"
        )
    audit = report["output_budget_audit"]
    lines.extend(
        [
            "",
            "The selective GPT-5.5 usage row is estimated from the unconditional run's pooled mean because the first run retained aggregate rather than per-record API usage. Call counts and accuracy are exact. Public list prices are used for comparability even though the university organization reported $0 spend.",
            "",
            "## Output-budget audit",
            "",
            f"At a 1,600-token response budget, {audit['output_token_limit_hits']} of 400 responses ({fmt_percent(audit['output_token_limit_hits'] / 400)}) ended incomplete. All three occurred in detector-selected records and were retained as incorrect without post-hoc reruns. The remaining 397 requests completed normally.",
            "",
            "## Paper-safe interpretation",
            "",
            "- The frozen detector allocates a limited frontier-model call budget substantially better than random routing.",
            "- Selective GPT-5.5 is more accurate and uses fewer generation calls and estimated total tokens than unconditional GPT-5.4-mini on this cohort.",
            "- Selective GPT-5.5 is not cheaper in retail dollars at current list prices; the stronger model's per-token price outweighs its lower call count.",
            "- Unconditional GPT-5.5 remains the accuracy ceiling in this experiment, so the result supports selective escalation under a call or token budget rather than universal superiority to full regeneration.",
            "- The output-cap failures show that response budget can affect observed accuracy, but the effect is limited to 0.75% of this run at the tested cap.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze frozen GPT-5.5 selective escalation on ProcessBench MATH"
    )
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    report = build_report(config)
    output_dir = resolve_path(str(config["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output_dir / "gpt_5_5_selective_escalation_report.json", report)
    markdown = markdown_report(report)
    (output_dir / "gpt_5_5_selective_escalation_report.md").write_text(
        markdown,
        encoding="utf-8",
    )
    print(markdown)
    print(f"Reports written to {output_dir}")


if __name__ == "__main__":
    main()

