import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np


REQUIRED_FILES = [
    "metrics.json",
    "clustering_summary.json",
    "command_log.json",
    "pred_labels.npy",
]


REQUIRED_METRICS = [
    "ACC",
    "NMI",
    "ARI",
    "Purity",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Validate LLM-GIMVC Stage3A clustering evaluation outputs.")
    parser.add_argument("--eval-dir", required=True)
    return parser.parse_args()


def load_json(path):
    with open(path, "r", encoding="utf-8") as fp:
        return json.load(fp)


def save_json(path, value):
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(value, fp, indent=2)


def add_check(checks, name, passed, message):
    checks.append({"name": name, "passed": bool(passed), "message": message})


def is_finite_number(value):
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def validate(eval_dir):
    checks = []
    errors = []
    warnings = []

    eval_dir_exists = eval_dir.is_dir()
    add_check(checks, "eval_dir_exists", eval_dir_exists, str(eval_dir))
    if not eval_dir_exists:
        errors.append("Evaluation directory does not exist: " + str(eval_dir))

    for filename in REQUIRED_FILES:
        exists = (eval_dir / filename).is_file()
        add_check(checks, "file_exists:" + filename, exists, filename)
        if not exists:
            errors.append("Missing required file: " + filename)

    metrics = None
    metrics_path = eval_dir / "metrics.json"
    if metrics_path.is_file():
        try:
            metrics = load_json(metrics_path)
            add_check(checks, "load_metrics_json", True, str(metrics_path))
        except Exception as exc:
            add_check(checks, "load_metrics_json", False, repr(exc))
            errors.append("Failed to load metrics.json: " + repr(exc))

    summary = None
    summary_path = eval_dir / "clustering_summary.json"
    if summary_path.is_file():
        try:
            summary = load_json(summary_path)
            add_check(checks, "load_clustering_summary", True, str(summary_path))
        except Exception as exc:
            add_check(checks, "load_clustering_summary", False, repr(exc))
            errors.append("Failed to load clustering_summary.json: " + repr(exc))

    pred_labels = None
    pred_path = eval_dir / "pred_labels.npy"
    if pred_path.is_file():
        try:
            pred_labels = np.load(pred_path)
            add_check(checks, "load_pred_labels", True, str(pred_path))
        except Exception as exc:
            add_check(checks, "load_pred_labels", False, repr(exc))
            errors.append("Failed to load pred_labels.npy: " + repr(exc))

    if metrics is not None:
        for key in REQUIRED_METRICS:
            exists = key in metrics
            add_check(checks, "metrics:has_" + key, exists, str(metrics.get(key)))
            if not exists:
                errors.append("metrics.json missing key: " + key)
                continue

            finite = is_finite_number(metrics[key])
            add_check(checks, "metrics:finite_" + key, finite, str(metrics[key]))
            if not finite:
                errors.append(key + " must be a finite numeric value")
                continue

            value = float(metrics[key])
            if key in {"ACC", "NMI", "Purity"}:
                in_range = 0.0 <= value <= 1.0
                add_check(checks, "metrics:range_" + key + "_0_1", in_range, str(value))
                if not in_range:
                    errors.append(key + " must be in [0,1]")
            elif key == "ARI":
                in_range = -1.0 <= value <= 1.0
                add_check(checks, "metrics:range_ARI_minus1_1", in_range, str(value))
                if not in_range:
                    errors.append("ARI must be in [-1,1]")

    if pred_labels is not None:
        is_1d = pred_labels.ndim == 1
        add_check(checks, "pred_labels:is_1d", is_1d, str(list(pred_labels.shape)))
        if not is_1d:
            errors.append("pred_labels.npy must be a one-dimensional array")

    if summary is not None:
        stage_ok = summary.get("stage") == "stage3a_clustering_eval"
        add_check(checks, "summary:stage", stage_ok, str(summary.get("stage")))
        if not stage_ok:
            errors.append('clustering_summary.json stage must be "stage3a_clustering_eval"')

        for key in ["representation", "input_shape", "rep_shape"]:
            exists = key in summary
            add_check(checks, "summary:has_" + key, exists, str(summary.get(key)))
            if not exists:
                errors.append("clustering_summary.json missing key: " + key)

        if pred_labels is not None and "input_shape" in summary and isinstance(summary.get("input_shape"), list):
            expected_n = summary["input_shape"][0] if summary["input_shape"] else None
            n_match = expected_n == int(pred_labels.shape[0])
            add_check(checks, "pred_labels:N_matches_input_shape", n_match, str(pred_labels.shape[0]) + " vs " + str(expected_n))
            if not n_match:
                errors.append("pred_labels length must match input_shape[0]")

        if metrics is not None and "metrics" in summary:
            summary_metrics = summary.get("metrics", {})
            metrics_match = all(summary_metrics.get(key) == metrics.get(key) for key in REQUIRED_METRICS)
            add_check(checks, "summary:metrics_match_metrics_json", metrics_match, "")
            if not metrics_match:
                warnings.append("summary metrics differ from metrics.json")

    report = {
        "stage": "stage3a_eval_validation",
        "eval_dir": str(eval_dir),
        "created_at": datetime.now().astimezone().isoformat(),
        "passed": len(errors) == 0,
        "warnings": warnings,
        "errors": errors,
        "metrics": metrics,
        "pred_labels_shape": list(pred_labels.shape) if pred_labels is not None else None,
        "checks": checks,
    }
    return report


def print_report(report):
    print("Stage3A evaluation validation: " + ("PASS" if report["passed"] else "FAIL"))
    print("Eval dir: " + report["eval_dir"])
    if report["metrics"]:
        print("Metrics:")
        for key in REQUIRED_METRICS:
            print("  " + key + ": " + str(report["metrics"].get(key)))
    if report["pred_labels_shape"] is not None:
        print("pred_labels shape: " + str(report["pred_labels_shape"]))
    for warning in report["warnings"]:
        print("WARNING: " + warning)
    if report["errors"]:
        print("Errors:")
        for error in report["errors"]:
            print("  - " + error)


def main():
    args = parse_args()
    eval_dir = Path(args.eval_dir)
    report = validate(eval_dir)
    if eval_dir.is_dir():
        save_json(eval_dir / "validation_report.json", report)
    print_report(report)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
