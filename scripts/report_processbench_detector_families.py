from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.io_utils import read_json, read_jsonl, write_json_atomic

from scripts.analyze_processbench_detector import (
    _validate_prediction_rows,
    evaluate_detector,
)
from scripts.report_processbench_heldout import (
    _detector_view,
    _flat_metrics,
    _interval,
    _load_and_validate_receipt,
    _metrics_for_indices,
    ids_sha256,
    join_blind_labels,
    sha256_file,
    validate_blind_predictions,
    validate_frozen_plan,
)


REPORT_SCHEMA_VERSION = 1
REFERENCE_NAME = "weighted_reference"
SUBMITTED_THRESHOLD = 0.20
FAMILY_CONFIGS: Dict[str, Dict[str, Any]] = {
    "verifier_only": {
        "scoring": {"risk_formula": "verifier_only"},
        "risk_threshold": SUBMITTED_THRESHOLD,
    },
    "contradiction_only": {
        "scoring": {"risk_formula": "contradiction_only"},
        "risk_threshold": SUBMITTED_THRESHOLD,
    },
    "additive": {
        "scoring": {"risk_formula": "additive"},
        "risk_threshold": SUBMITTED_THRESHOLD,
    },
    REFERENCE_NAME: {
        "scoring": {
            "risk_formula": "weighted",
            "verifier_weight": 0.75,
            "contradiction_weight": 0.25,
        },
        "risk_threshold": SUBMITTED_THRESHOLD,
    },
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _point_metrics(result: Mapping[str, Any]) -> Dict[str, Optional[float]]:
    return _flat_metrics(
        result["localization"],
        result["risk_association"]["trace_level"],
        result["risk_association"]["step_level"],
    )


def paired_family_bootstrap(
    records: Sequence[Mapping[str, Any]],
    *,
    configs: Mapping[str, Mapping[str, Any]] = FAMILY_CONFIGS,
    reference_name: str = REFERENCE_NAME,
    resamples: int,
    seed: int,
    confidence_level: float,
) -> Dict[str, Any]:
    _require(resamples > 0, "Bootstrap resamples must be positive")
    _require(reference_name in configs, f"Unknown reference detector {reference_name!r}")
    error_indices = [
        index for index, record in enumerate(records) if record["gold_label"] != -1
    ]
    correct_indices = [
        index for index, record in enumerate(records) if record["gold_label"] == -1
    ]
    _require(bool(error_indices), "Bootstrap requires at least one error trace")
    _require(bool(correct_indices), "Bootstrap requires at least one correct trace")

    views = {
        name: _detector_view(records, config)
        for name, config in configs.items()
    }
    samples: Dict[str, Dict[str, List[float]]] = {
        name: {} for name in configs
    }
    deltas: Dict[str, Dict[str, List[float]]] = {
        name: {} for name in configs if name != reference_name
    }
    rng = random.Random(seed)

    for _ in range(resamples):
        indices = [rng.choice(error_indices) for _ in error_indices]
        indices.extend(rng.choice(correct_indices) for _ in correct_indices)
        replicate = {
            name: _metrics_for_indices(view, indices)
            for name, view in views.items()
        }
        for name, metrics in replicate.items():
            for metric, value in metrics.items():
                if value is not None:
                    samples[name].setdefault(metric, []).append(float(value))

        reference = replicate[reference_name]
        for name, metrics in replicate.items():
            if name == reference_name:
                continue
            for metric, value in metrics.items():
                reference_value = reference[metric]
                if value is not None and reference_value is not None:
                    deltas[name].setdefault(metric, []).append(
                        float(value) - float(reference_value)
                    )

    return {
        "detector_intervals": {
            name: {
                metric: _interval(values, confidence_level)
                for metric, values in metric_samples.items()
            }
            for name, metric_samples in samples.items()
        },
        "paired_delta_intervals": {
            name: {
                metric: _interval(values, confidence_level)
                for metric, values in metric_samples.items()
            }
            for name, metric_samples in deltas.items()
        },
    }


def build_family_report(
    *,
    development_records: Sequence[Mapping[str, Any]],
    heldout_records: Sequence[Mapping[str, Any]],
    plan: Mapping[str, Any],
    bootstrap_resamples: Optional[int] = None,
) -> Dict[str, Any]:
    validated_plan = validate_frozen_plan(plan)
    _validate_prediction_rows(development_records)
    _validate_prediction_rows(heldout_records)

    development_results = {
        name: evaluate_detector(
            development_records,
            scoring_cfg=config["scoring"],
            threshold=float(config["risk_threshold"]),
        )
        for name, config in FAMILY_CONFIGS.items()
    }
    heldout_results = {
        name: evaluate_detector(
            heldout_records,
            scoring_cfg=config["scoring"],
            threshold=float(config["risk_threshold"]),
        )
        for name, config in FAMILY_CONFIGS.items()
    }

    bootstrap_cfg = validated_plan["bootstrap"]
    resamples = (
        int(bootstrap_cfg["resamples"])
        if bootstrap_resamples is None
        else int(bootstrap_resamples)
    )
    bootstrap = paired_family_bootstrap(
        heldout_records,
        resamples=resamples,
        seed=int(bootstrap_cfg["seed"]),
        confidence_level=float(bootstrap_cfg["confidence_level"]),
    )

    reference_metrics = _point_metrics(heldout_results[REFERENCE_NAME])
    paired_comparisons = {}
    for name, result in heldout_results.items():
        if name == REFERENCE_NAME:
            continue
        metrics = _point_metrics(result)
        paired_comparisons[name] = {
            "direction": f"{name}_minus_{REFERENCE_NAME}",
            "point_deltas": {
                metric: (
                    None
                    if value is None or reference_metrics[metric] is None
                    else float(value) - float(reference_metrics[metric])
                )
                for metric, value in metrics.items()
            },
            "confidence_intervals": bootstrap["paired_delta_intervals"][name],
        }

    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report": "processbench_fixed_threshold_detector_family_ablation",
        "study_role": "post_heldout_diagnostic_component_ablation",
        "selection_performed": False,
        "configuration_policy": {
            "threshold_source": "submitted_primary_detector",
            "fixed_risk_threshold": SUBMITTED_THRESHOLD,
            "same_threshold_for_all_families": True,
            "heldout_results_used_for_configuration_selection": False,
            "interpretation": (
                "The common submitted threshold isolates formula behavior. "
                "This diagnostic was defined after held-out unblinding and must "
                "not be described as a preregistered or development-selected comparison."
            ),
        },
        "records": {
            "development": len(development_records),
            "heldout": len(heldout_records),
        },
        "development": {
            "role": "descriptive_only_no_new_selection",
            "detectors": development_results,
        },
        "heldout": {
            "detectors": {
                name: {
                    **result,
                    "confidence_intervals": bootstrap["detector_intervals"][name],
                }
                for name, result in heldout_results.items()
            },
            "paired_comparisons_to_weighted_reference": paired_comparisons,
        },
        "frozen_operating_point_comparison": {
            "status": "kept_separate",
            "detectors": dict(validated_plan["detectors"]),
            "reason": (
                "The development-selected verifier-only operating point uses "
                "tau=0.05, while this component ablation fixes tau=0.20."
            ),
        },
        "bootstrap": {
            "method": "stratified_nonparametric_percentile_bootstrap",
            "strata": "gold_error_vs_correct_trace",
            "paired_comparison": True,
            "reference_detector": REFERENCE_NAME,
            "resamples": resamples,
            "seed": int(bootstrap_cfg["seed"]),
            "confidence_level": float(bootstrap_cfg["confidence_level"]),
        },
    }


def report_from_files(
    *,
    development_predictions_path: Path,
    heldout_predictions_path: Path,
    labels_path: Path,
    plan_path: Path,
    receipt_path: Path,
    bootstrap_resamples: Optional[int] = None,
) -> Dict[str, Any]:
    plan = validate_frozen_plan(read_json(plan_path))
    development = list(read_jsonl(development_predictions_path))
    evidence = plan.get("development_evidence", {})
    _require(
        evidence.get("predictions_sha256") == sha256_file(development_predictions_path),
        "Development prediction hash differs from the frozen detector plan",
    )
    _validate_prediction_rows(development)

    blind_predictions = list(read_jsonl(heldout_predictions_path))
    validate_blind_predictions(blind_predictions, plan)
    receipt = _load_and_validate_receipt(
        receipt_path=receipt_path,
        plan_path=plan_path,
        predictions_path=heldout_predictions_path,
        predictions=blind_predictions,
    )
    actual_label_hash = sha256_file(labels_path)
    _require(
        actual_label_hash == plan["heldout_partition"]["labels_sha256"].lower(),
        "Held-out label hash differs from the frozen detector plan",
    )
    heldout = join_blind_labels(blind_predictions, list(read_jsonl(labels_path)))

    report = build_family_report(
        development_records=development,
        heldout_records=heldout,
        plan=plan,
        bootstrap_resamples=bootstrap_resamples,
    )
    report["inputs"] = {
        "plan_sha256": sha256_file(plan_path),
        "development_predictions_sha256": sha256_file(development_predictions_path),
        "heldout_predictions_sha256": sha256_file(heldout_predictions_path),
        "heldout_predictions_ids_sha256": ids_sha256(blind_predictions),
        "prediction_receipt_sha256": sha256_file(receipt_path),
        "heldout_labels_sha256": actual_label_hash,
        "pre_unblinding_receipt_confirmed": receipt.get("unblinded") is False,
    }
    report["heldout_partition"] = dict(plan["heldout_partition"])
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Report a post-hoc, fixed-threshold ProcessBench detector-family "
            "ablation from frozen scores"
        )
    )
    parser.add_argument("--development-predictions", type=Path, required=True)
    parser.add_argument("--heldout-predictions", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        help="Override only for testing; omit for the frozen 10,000-resample setting",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite detector-family report: {args.output}")
    report = report_from_files(
        development_predictions_path=args.development_predictions,
        heldout_predictions_path=args.heldout_predictions,
        labels_path=args.labels,
        plan_path=args.plan,
        receipt_path=args.receipt,
        bootstrap_resamples=args.bootstrap_resamples,
    )
    write_json_atomic(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
