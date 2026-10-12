from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Mapping, Sequence

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_processbench_math_challenge import (
    answer_correct,
    apply_policy_rows,
    load_pool,
    summarize_policy,
)
from scripts.analyze_unconditional_regeneration_control import (
    build_report as build_unconditional_report,
    resolve_path,
)
from src.io_utils import write_json_atomic
from src.task_profiles import get_task_profile


def _proposal(source: Mapping[str, Any]) -> Mapping[str, Any] | None:
    proposals = source["candidate_pool"].get("proposals", [])
    return proposals[0] if proposals else None


def _policy_row(
    source: Mapping[str, Any],
    *,
    final_answer: Any,
    attempted: bool,
    accepted: bool,
) -> Dict[str, Any]:
    original_risks = source["candidate_pool"]["original_score"].get("risks", [])
    proposal = _proposal(source)
    candidate_risks = (
        proposal.get("candidate_score", {}).get("risks", []) if proposal else []
    )
    final_risks = candidate_risks if accepted and candidate_risks else original_risks
    return {
        "id": str(source["id"]),
        "original_correct": answer_correct(source, source.get("model_answer")),
        "final_correct": answer_correct(source, final_answer),
        "attempted": attempted,
        "accepted": accepted,
        "risk_reduction": (
            mean(original_risks) - mean(final_risks)
            if original_risks and final_risks
            else 0.0
        ),
    }


def apply_risk_margin_rows(
    rows: Sequence[Mapping[str, Any]], minimum_improvement: float
) -> list[Dict[str, Any]]:
    results = []
    for source in rows:
        proposal = _proposal(source)
        accepted = bool(
            proposal is not None
            and float(proposal.get("improvement", 0.0)) >= minimum_improvement
        )
        final_answer = (
            proposal.get("candidate_answer")
            if accepted and proposal is not None
            else source.get("model_answer")
        )
        results.append(
            _policy_row(
                source,
                final_answer=final_answer,
                attempted=proposal is not None,
                accepted=accepted,
            )
        )
    return results


def analyze_answer_change_only_judging(
    rows: Sequence[Mapping[str, Any]],
    *,
    acceptance: Mapping[str, Any],
) -> Dict[str, Any]:
    profile = get_task_profile("math")
    guard_rows = apply_policy_rows(rows, "judge_guard", acceptance)
    results = []
    eligible = []
    skipped = []
    required = []
    for source, guard_row in zip(rows, guard_rows):
        proposal = _proposal(source)
        is_eligible = bool(
            proposal is not None
            and float(proposal.get("improvement", 0.0)) >= 0.0
        )
        same_answer = bool(
            proposal is not None
            and profile.normalize_answer(source.get("model_answer"))
            == profile.normalize_answer(proposal.get("candidate_answer"))
        )
        if is_eligible and proposal is not None:
            item = (source, proposal)
            eligible.append(item)
            (skipped if same_answer else required).append(item)

        if is_eligible and same_answer:
            results.append(
                _policy_row(
                    source,
                    final_answer=source.get("model_answer"),
                    attempted=proposal is not None,
                    accepted=False,
                )
            )
        else:
            results.append(dict(guard_row))

    return {
        "rows": results,
        "eligible_judge_calls": len(eligible),
        "skipped_same_answer_calls": len(skipped),
        "required_answer_change_calls": len(required),
        "eligible": eligible,
        "skipped": skipped,
        "required": required,
    }


def _operation(metrics_path: Path, operation: str) -> Dict[str, Any]:
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    return dict(payload["operations"][operation])


def _acceptance_prompt(source: Mapping[str, Any], proposal: Mapping[str, Any]) -> str:
    profile = get_task_profile("math")
    return profile.build_acceptance_prompt(
        question=str(source["question"]),
        original_trace=str(source["model_trace"]),
        original_answer=str(source["model_answer"]),
        repaired_trace=str(proposal["candidate_trace"]),
        repaired_answer=str(proposal["candidate_answer"]),
    )


def estimate_retained_judge_usage(
    *,
    operation: Mapping[str, Any],
    eligible: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    required: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
) -> Dict[str, Any]:
    all_prompt_chars = sum(len(_acceptance_prompt(source, proposal)) for source, proposal in eligible)
    kept_prompt_chars = sum(len(_acceptance_prompt(source, proposal)) for source, proposal in required)
    input_fraction = kept_prompt_chars / all_prompt_chars if all_prompt_chars else 0.0

    def response_chars(items: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]]) -> int:
        return sum(
            len(json.dumps(proposal["judge"], separators=(",", ":"), sort_keys=True))
            for _, proposal in items
            if isinstance(proposal.get("judge"), dict)
        )

    all_response_chars = response_chars(eligible)
    kept_response_chars = response_chars(required)
    output_fraction = (
        kept_response_chars / all_response_chars if all_response_chars else 0.0
    )
    estimated_input = round(float(operation["input_tokens"]) * input_fraction)
    estimated_output = round(float(operation["output_tokens"]) * output_fraction)
    return {
        "method": "aggregate_provider_tokens_allocated_by_prompt_and_response_character_share",
        "logical_calls": len(required),
        "input_tokens": estimated_input,
        "output_tokens": estimated_output,
        "total_tokens": estimated_input + estimated_output,
        "input_fraction_retained": input_fraction,
        "output_fraction_retained": output_fraction,
        "note": "The provider metrics store operation aggregates, not per-record usage; token savings are estimates, while skipped call counts and policy outcomes are exact.",
    }


def build_report(config: Mapping[str, Any]) -> Dict[str, Any]:
    base_config_path = resolve_path(str(config["base_analysis_config"]))
    base_config = yaml.safe_load(base_config_path.read_text(encoding="utf-8"))
    base_report = build_unconditional_report(base_config)
    pool_spec = base_config["full_regeneration_candidate_pool"]
    rows = load_pool(
        resolve_path(str(pool_spec["path"])),
        str(pool_spec["sha256"]),
        "full_regeneration",
    )
    acceptance = base_config["acceptance"]

    answer_change = analyze_answer_change_only_judging(
        rows,
        acceptance=acceptance,
    )
    risk_only_rows = apply_policy_rows(rows, "risk_only", acceptance)
    judge_guard_rows = apply_policy_rows(rows, "judge_guard", acceptance)
    risk_margin_rows = apply_risk_margin_rows(
        rows,
        float(config["risk_margin"]["minimum_improvement"]),
    )

    pool_metrics_path = resolve_path(str(base_config["metrics"]["triggered_candidate_pool"]))
    detector_metrics_path = resolve_path(str(base_config["metrics"]["detector"]))
    pool_payload = json.loads(pool_metrics_path.read_text(encoding="utf-8"))
    detector_payload = json.loads(detector_metrics_path.read_text(encoding="utf-8"))
    generation = _operation(pool_metrics_path, "openai.trace_generation")
    verification = _operation(pool_metrics_path, "openai.step_verification")
    judging = _operation(pool_metrics_path, "openai.acceptance_judging")
    estimated_judging = estimate_retained_judge_usage(
        operation=judging,
        eligible=answer_change["eligible"],
        required=answer_change["required"],
    )
    detection_tokens = int(detector_payload["totals"]["total_tokens"])
    generation_tokens = int(generation["total_tokens"])
    verification_tokens = int(verification["total_tokens"])
    judging_tokens = int(judging["total_tokens"])

    policies = {
        "unconditional_regeneration": {
            **base_report["methods"]["unconditional_regeneration"],
            "provider_tokens": int(
                base_report["usage"]["unconditional_generation"]["total_tokens"]
            ),
            "token_status": "recorded",
        },
        "detector_gated_replace": {
            **base_report["methods"]["detector_gated_replace"],
            "provider_tokens": detection_tokens + generation_tokens,
            "token_status": "recorded_stage_sum",
        },
        "risk_only": {
            **summarize_policy(risk_only_rows),
            "provider_tokens": detection_tokens + generation_tokens + verification_tokens,
            "token_status": "recorded_stage_sum",
        },
        "risk_margin": {
            **summarize_policy(risk_margin_rows),
            "provider_tokens": detection_tokens + generation_tokens + verification_tokens,
            "token_status": "recorded_stage_sum",
        },
        "answer_change_only_judge": {
            **summarize_policy(answer_change["rows"]),
            "provider_tokens": (
                detection_tokens
                + generation_tokens
                + verification_tokens
                + int(estimated_judging["total_tokens"])
            ),
            "token_status": "estimated_judge_subset",
        },
        "judge_guard": {
            **summarize_policy(judge_guard_rows),
            "provider_tokens": detection_tokens
            + generation_tokens
            + verification_tokens
            + judging_tokens,
            "token_status": "recorded_stage_sum",
        },
    }

    return {
        "analysis_name": config["analysis_name"],
        "protocol_role": config["protocol_role"],
        "source_config": str(base_config_path),
        "risk_margin": dict(config["risk_margin"]),
        "stage_tokens": {
            "detection": detection_tokens,
            "generation": generation_tokens,
            "candidate_verification": verification_tokens,
            "acceptance_judging": judging_tokens,
            "full_stepguard": int(detector_payload["totals"]["total_tokens"])
            + int(pool_payload["totals"]["total_tokens"]),
        },
        "answer_change_only_judging": {
            "eligible_judge_calls": answer_change["eligible_judge_calls"],
            "skipped_same_answer_calls": answer_change["skipped_same_answer_calls"],
            "required_answer_change_calls": answer_change["required_answer_change_calls"],
            "estimated_retained_usage": estimated_judging,
            "estimated_tokens_saved": judging_tokens
            - int(estimated_judging["total_tokens"]),
        },
        "policies": policies,
        "scope": [
            "All policy outcomes are offline replays over the frozen 400-record candidate pool.",
            "The risk-margin threshold was selected during post-hoc exploration of the 100-record pilot and is exploratory rather than confirmatory.",
            "Answer-change-only judging keeps the original trace when normalized answers match; this preserves final-answer outcomes but does not evaluate whether the candidate reasoning is better.",
        ],
    }


def _pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def markdown_report(report: Mapping[str, Any]) -> str:
    lines = [
        "# ProcessBench MATH efficiency-policy analysis",
        "",
        "This is an offline, post-hoc replay over the frozen 400-record full-regeneration candidate pool. No provider calls are made.",
        "",
        "## Accuracy, regressions, and provider-token accounting",
        "",
        "| Policy | Final accuracy | W->C | C->W | Accepted/attempted | Provider tokens | Token status |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, metrics in report["policies"].items():
        accepted = metrics.get("accepted")
        attempted = metrics.get("attempted")
        accepted_text = "--" if accepted is None else f"{accepted}/{attempted}"
        lines.append(
            f"| {name.replace('_', ' ')} | {_pct(metrics['final_accuracy'])} | "
            f"{metrics['wrong_to_correct']} | {metrics['correct_to_wrong']} | "
            f"{accepted_text} | {metrics['provider_tokens']:,} | {metrics['token_status']} |"
        )

    answer_change = report["answer_change_only_judging"]
    lines.extend(
        [
            "",
            "## Answer-change-only judging",
            "",
            f"- Judge-eligible risk-improved candidates: {answer_change['eligible_judge_calls']}.",
            f"- Same-answer judge calls skipped: {answer_change['skipped_same_answer_calls']}.",
            f"- Answer-changing judge calls retained: {answer_change['required_answer_change_calls']}.",
            f"- Estimated provider tokens saved: {answer_change['estimated_tokens_saved']:,}.",
            "- Accuracy and final-answer transitions are exact offline results. Token savings are estimated from aggregate provider usage using prompt/response character shares because per-record token usage was not stored.",
            "",
            "## Interpretation",
            "",
            "- Skipping judgment when the normalized answer is unchanged reduces acceptance overhead without changing final-answer accuracy or regression counts.",
            "- The exploratory risk-margin policy removes the LLM judge entirely and occupies a middle point between the conservative judge guard and permissive risk-only acceptance.",
            "- Neither optimization resolves the dominant detector cost; true end-to-end token efficiency still requires a substantially cheaper detector or a detector that avoids rereading every complete trace.",
            "",
            "## Scope",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in report["scope"])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay low-overhead StepGuard policies over frozen MATH candidates"
    )
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    report = build_report(config)
    output_dir = resolve_path(str(config["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output_dir / "efficiency_policy_report.json", report)
    markdown = markdown_report(report)
    (output_dir / "efficiency_policy_report.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"Reports written to {output_dir}")


if __name__ == "__main__":
    main()
