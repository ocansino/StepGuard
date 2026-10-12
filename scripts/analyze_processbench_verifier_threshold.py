from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_processbench_detector import evaluate_detector
from scripts.processbench_runner import validate_runtime_config
from src.config import load_config
from src.io_utils import read_jsonl, write_json_atomic


ANALYSIS_SCHEMA_VERSION = 1
THRESHOLD_GRID = tuple(index / 20 for index in range(1, 20))
VERIFIER_ONLY_SCORING = {"risk_formula": "verifier_only"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ids_sha256(records: Sequence[Mapping[str, Any]]) -> str:
    digest = hashlib.sha256()
    for record in records:
        digest.update(str(record["id"]).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def selection_objective(result: Mapping[str, Any]) -> Tuple[float, ...]:
    localization = result["localization"]
    official = localization["official_processbench"]
    additional = localization["additional_metrics"]
    step = result["risk_association"]["step_level"]
    threshold = float(result["configuration"]["risk_threshold"])
    return (
        float(official["f1"] if official["f1"] is not None else -1.0),
        float(additional["overall_exact_label_accuracy"]),
        float(step["f1"] if step["f1"] is not None else -1.0),
        -float(step["false_positive_rate"] if step["false_positive_rate"] is not None else 1.0),
        -abs(threshold - 0.20),
        threshold,
    )


def validate_prediction_identity(
    records: Sequence[Mapping[str, Any]],
    *,
    provider: str,
    model_name: str,
    dataset_path: str,
) -> None:
    require(bool(records), "Development prediction file is empty")
    for record in records:
        identity = record.get("detector_identity")
        require(isinstance(identity, Mapping), f"{record.get('id')}: missing detector identity")
        context = identity.get("context")
        require(
            isinstance(context, Mapping),
            f"{record.get('id')}: missing detector identity context",
        )
        require(context.get("provider") == provider, f"{record.get('id')}: provider mismatch")
        require(context.get("model") == model_name, f"{record.get('id')}: model mismatch")
        require(
            context.get("dataset_path") == dataset_path,
            f"{record.get('id')}: dataset mismatch",
        )
        scoring = identity.get("scoring")
        require(isinstance(scoring, Mapping), f"{record.get('id')}: missing scoring identity")
        require(
            scoring.get("risk_formula") == "verifier_only",
            f"{record.get('id')}: development run was not verifier-only",
        )


def analyze_thresholds(
    records: Sequence[Mapping[str, Any]],
    *,
    provider: str,
    model_name: str,
    dataset_path: str,
    source_config: str,
    predictions_path: Path,
    expected_records: int,
    threshold_grid: Sequence[float] = THRESHOLD_GRID,
) -> Dict[str, Any]:
    require(len(records) == expected_records, f"Expected {expected_records} records, found {len(records)}")
    require(len({record.get("id") for record in records}) == len(records), "Duplicate record ids")
    validate_prediction_identity(
        records,
        provider=provider,
        model_name=model_name,
        dataset_path=dataset_path,
    )
    require(bool(threshold_grid), "Threshold grid is empty")
    candidates: List[Dict[str, Any]] = []
    for threshold in threshold_grid:
        require(0 <= threshold <= 1, "Threshold grid values must be in [0, 1]")
        candidates.append(
            evaluate_detector(
                records,
                scoring_cfg=VERIFIER_ONLY_SCORING,
                threshold=float(threshold),
            )
        )
    ranked = sorted(candidates, key=selection_objective, reverse=True)
    return {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "analysis": "processbench_cross_verifier_development_threshold_selection",
        "status": "development_selected_not_heldout_evidence",
        "provider": provider,
        "model": model_name,
        "source_config": source_config,
        "source_predictions": str(predictions_path),
        "source_predictions_sha256": sha256_file(predictions_path),
        "dataset_path": dataset_path,
        "records": len(records),
        "record_ids_sha256": ids_sha256(records),
        "scoring": dict(VERIFIER_ONLY_SCORING),
        "threshold_grid": [float(value) for value in threshold_grid],
        "selection_objective": [
            "maximize official ProcessBench F1",
            "maximize exact first-error label accuracy",
            "maximize evaluable-step F1",
            "minimize evaluable-step false-positive rate",
            "minimize distance from submitted threshold 0.20",
            "prefer the higher threshold if all earlier criteria tie",
        ],
        "selected": ranked[0],
        "top_10": ranked[:10],
    }


def analyze_from_config(config_path: Path) -> Tuple[Dict[str, Any], Path]:
    cfg = load_config(config_path)
    resolved = validate_runtime_config(cfg)
    processbench_cfg = cfg.raw.get("processbench") or {}
    scoring_cfg = cfg.raw.get("scoring") or {}
    require(not resolved["blinded"], "Threshold selection requires a labeled development config")
    require(
        processbench_cfg.get("purpose")
        == "cross_verifier_development_calibration_not_heldout_evidence",
        "Config is not a cross-verifier development-calibration run",
    )
    require(scoring_cfg.get("risk_formula") == "verifier_only", "Config must use verifier_only")
    run_dir = Path(cfg.output_dir) / cfg.run_name
    predictions_path = run_dir / "processbench_predictions.jsonl"
    require(predictions_path.exists(), f"Missing development predictions: {predictions_path}")
    records = list(read_jsonl(predictions_path))
    report = analyze_thresholds(
        records,
        provider=resolved["provider"],
        model_name=resolved["model_name"],
        dataset_path=cfg.dataset_path,
        source_config=str(config_path),
        predictions_path=predictions_path,
        expected_records=resolved["records"],
    )
    return report, run_dir / "development_verifier_threshold_analysis.json"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select a verifier-only ProcessBench threshold on development data",
    )
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    report, output_path = analyze_from_config(args.config)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite analysis: {output_path}")
    write_json_atomic(output_path, report)
    selected = report["selected"]
    summary = {
        "provider": report["provider"],
        "model": report["model"],
        "records": report["records"],
        "selected_threshold": selected["configuration"]["risk_threshold"],
        "official_processbench": selected["localization"]["official_processbench"],
        "output": str(output_path),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
