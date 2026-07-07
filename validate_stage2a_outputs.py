import argparse
import json
from datetime import datetime
from pathlib import Path

import torch


REQUIRED_STAGE2A_FILES = [
    "y_llm.pt",
    "c_llm.pt",
    "s_cons.pt",
    "query_mask.pt",
    "llm_records.jsonl",
    "run_summary.json",
    "command_log.json",
]


REQUIRED_STAGE1_FILES = [
    "y_stat.pt",
    "latent_fea.pt",
    "available_mask.pt",
    "inc_mask.pt",
    "labels.pt",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Validate Stage2A LLM semantic path outputs for Fusion Gate input.")
    parser.add_argument("--stage2a-dir", required=True)
    parser.add_argument("--stage1-dir", required=True)
    parser.add_argument("--allow-partial", action="store_true", help="Allow partial outputs to pass with a warning.")
    return parser.parse_args()


def load_tensor(path):
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        value = torch.load(path, map_location="cpu")
    if not torch.is_tensor(value):
        raise TypeError(str(path) + " did not contain a torch.Tensor")
    return value


def load_json(path):
    with open(path, "r", encoding="utf-8") as fp:
        return json.load(fp)


def save_json(path, value):
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(value, fp, indent=2)


def shape_list(tensor):
    return list(tensor.shape)


def add_check(checks, name, passed, message):
    checks.append({"name": name, "passed": bool(passed), "message": message})


def is_binary_tensor(tensor):
    if tensor.dtype == torch.bool:
        return True
    unique_values = torch.unique(tensor.detach().cpu())
    return all(value.item() in (0, 1) for value in unique_values)


def validate(stage2a_dir, stage1_dir, allow_partial=False):
    checks = []
    errors = []
    warnings = []

    add_check(checks, "stage2a_dir_exists", stage2a_dir.is_dir(), str(stage2a_dir))
    if not stage2a_dir.is_dir():
        errors.append("Stage2A directory does not exist: " + str(stage2a_dir))

    add_check(checks, "stage1_dir_exists", stage1_dir.is_dir(), str(stage1_dir))
    if not stage1_dir.is_dir():
        errors.append("Stage1 directory does not exist: " + str(stage1_dir))

    for filename in REQUIRED_STAGE2A_FILES:
        exists = (stage2a_dir / filename).is_file()
        add_check(checks, "stage2a_file_exists:" + filename, exists, filename)
        if not exists:
            errors.append("Missing Stage2A required file: " + filename)

    for filename in REQUIRED_STAGE1_FILES:
        exists = (stage1_dir / filename).is_file()
        add_check(checks, "stage1_file_exists:" + filename, exists, filename)
        if not exists:
            errors.append("Missing Stage1 required file: " + filename)

    tensors = {}
    for name, path in {
        "y_llm": stage2a_dir / "y_llm.pt",
        "c_llm": stage2a_dir / "c_llm.pt",
        "s_cons": stage2a_dir / "s_cons.pt",
        "query_mask": stage2a_dir / "query_mask.pt",
        "y_stat": stage1_dir / "y_stat.pt",
        "latent_fea": stage1_dir / "latent_fea.pt",
        "available_mask": stage1_dir / "available_mask.pt",
        "inc_mask": stage1_dir / "inc_mask.pt",
        "labels": stage1_dir / "labels.pt",
    }.items():
        if not path.is_file():
            continue
        try:
            tensors[name] = load_tensor(path)
            add_check(checks, "load_tensor:" + name, True, str(path))
        except Exception as exc:
            add_check(checks, "load_tensor:" + name, False, repr(exc))
            errors.append("Failed to load tensor " + name + ": " + repr(exc))

    run_summary = None
    summary_path = stage2a_dir / "run_summary.json"
    if summary_path.is_file():
        try:
            run_summary = load_json(summary_path)
            add_check(checks, "load_run_summary", True, str(summary_path))
        except Exception as exc:
            add_check(checks, "load_run_summary", False, repr(exc))
            errors.append("Failed to load run_summary.json: " + repr(exc))

    if (stage2a_dir / "llm_records.jsonl").is_file():
        with open(stage2a_dir / "llm_records.jsonl", "r", encoding="utf-8") as fp:
            record_count = sum(1 for line in fp if line.strip())
    else:
        record_count = None

    y_llm = tensors.get("y_llm")
    c_llm = tensors.get("c_llm")
    s_cons = tensors.get("s_cons")
    query_mask = tensors.get("query_mask")
    y_stat = tensors.get("y_stat")
    latent_fea = tensors.get("latent_fea")
    available_mask = tensors.get("available_mask")
    inc_mask = tensors.get("inc_mask")
    labels = tensors.get("labels")

    if y_llm is not None and y_stat is not None and latent_fea is not None:
        passed = y_llm.shape == y_stat.shape == latent_fea.shape
        add_check(checks, "shape:y_llm_y_stat_latent_fea_match", passed, str(shape_list(y_llm)) + " / " + str(shape_list(y_stat)) + " / " + str(shape_list(latent_fea)))
        if not passed:
            errors.append("y_llm.shape must equal y_stat.shape and latent_fea.shape")

    if c_llm is not None and s_cons is not None and query_mask is not None and available_mask is not None:
        passed = c_llm.shape == s_cons.shape == query_mask.shape == available_mask.shape
        add_check(checks, "shape:c_llm_s_cons_query_mask_available_mask_match", passed, str(shape_list(c_llm)) + " / " + str(shape_list(available_mask)))
        if not passed:
            errors.append("c_llm, s_cons, query_mask, and available_mask shapes must match")

    if labels is not None and y_stat is not None:
        passed = labels.ndim == 1 and y_stat.ndim == 3 and labels.shape[0] == y_stat.shape[0]
        add_check(checks, "shape:labels_N_match", passed, str(shape_list(labels)))
        if not passed:
            errors.append("labels must be [N] and match Stage1 tensors")

    for name in ["y_llm", "c_llm", "s_cons"]:
        tensor = tensors.get(name)
        if tensor is None:
            continue
        passed = bool(torch.isfinite(tensor).all().item())
        add_check(checks, "finite:" + name, passed, "finite=" + str(passed))
        if not passed:
            errors.append(name + " contains NaN or Inf")

    if c_llm is not None:
        passed = bool(((c_llm >= 0) & (c_llm <= 1)).all().item())
        add_check(checks, "range:c_llm_0_1", passed, "min=" + str(float(c_llm.min())) + ", max=" + str(float(c_llm.max())))
        if not passed:
            errors.append("c_llm must be in [0,1]")

    if s_cons is not None:
        passed = bool(((s_cons >= 0) & (s_cons <= 1)).all().item())
        add_check(checks, "range:s_cons_0_1", passed, "min=" + str(float(s_cons.min())) + ", max=" + str(float(s_cons.max())))
        if not passed:
            errors.append("s_cons must be in [0,1]")

    if query_mask is not None:
        passed = is_binary_tensor(query_mask)
        add_check(checks, "values:query_mask_binary", passed, str(torch.unique(query_mask).tolist()))
        if not passed:
            errors.append("query_mask must be binary 0/1 or bool")

    if query_mask is not None and available_mask is not None:
        expected_query_mask = 1 - available_mask.to(torch.int64)
        passed = torch.equal(query_mask.to(torch.int64), expected_query_mask)
        add_check(checks, "values:query_mask_equals_one_minus_available_mask", passed, "query_sum=" + str(int(query_mask.sum().item())))
        if not passed:
            errors.append("query_mask must equal 1 - available_mask")

    if inc_mask is not None and available_mask is not None:
        passed = torch.equal(inc_mask.to(torch.int64), available_mask.to(torch.int64))
        add_check(checks, "values:inc_mask_matches_available_mask", passed, "")
        if not passed:
            errors.append("inc_mask must match available_mask for current Stage1 protocol")

    if run_summary is not None:
        passed = run_summary.get("stage") == "stage2a_llm_semantic_path"
        add_check(checks, "summary:stage", passed, str(run_summary.get("stage")))
        if not passed:
            errors.append("run_summary stage must be stage2a_llm_semantic_path")

        for key in ["safe_for_fusion", "is_partial", "num_processed_samples", "num_total_samples"]:
            passed = key in run_summary
            add_check(checks, "summary:has_" + key, passed, str(run_summary.get(key)))
            if not passed:
                errors.append("run_summary missing key: " + key)

        if "num_processed_samples" in run_summary and "num_total_samples" in run_summary:
            processed = run_summary.get("num_processed_samples")
            total = run_summary.get("num_total_samples")
            passed = isinstance(processed, int) and isinstance(total, int) and 0 <= processed <= total
            add_check(checks, "summary:processed_total_reasonable", passed, str(processed) + "/" + str(total))
            if not passed:
                errors.append("num_processed_samples and num_total_samples are not reasonable")

        is_partial = bool(run_summary.get("is_partial", False))
        safe_for_fusion = bool(run_summary.get("safe_for_fusion", False))
        if is_partial:
            warning = "partial output is not safe for fusion"
            warnings.append(warning)
            if not allow_partial:
                errors.append("partial output requires --allow-partial to validate successfully")
            add_check(checks, "summary:partial_safe_for_fusion_false", not safe_for_fusion, str(safe_for_fusion))
            if safe_for_fusion:
                errors.append("partial run must have safe_for_fusion=false")
        else:
            add_check(checks, "summary:full_safe_for_fusion_true", safe_for_fusion, str(safe_for_fusion))
            if not safe_for_fusion:
                errors.append("full run must have safe_for_fusion=true")

    report = {
        "stage": "stage2a_validation",
        "stage2a_dir": str(stage2a_dir),
        "stage1_dir": str(stage1_dir),
        "created_at": datetime.now().astimezone().isoformat(),
        "passed": len(errors) == 0,
        "allow_partial": bool(allow_partial),
        "warnings": warnings,
        "errors": errors,
        "record_count": record_count,
        "tensor_shapes": {name: shape_list(tensor) for name, tensor in tensors.items()},
        "checks": checks,
    }
    return report


def print_report(report):
    print("Stage2A validation: " + ("PASS" if report["passed"] else "FAIL"))
    print("Stage2A dir: " + report["stage2a_dir"])
    print("Stage1 dir: " + report["stage1_dir"])
    if report["record_count"] is not None:
        print("LLM records: " + str(report["record_count"]))
    for warning in report["warnings"]:
        print("WARNING: " + warning)
    if report["errors"]:
        print("Errors:")
        for error in report["errors"]:
            print("  - " + error)


def main():
    args = parse_args()
    stage2a_dir = Path(args.stage2a_dir)
    stage1_dir = Path(args.stage1_dir)
    report = validate(stage2a_dir, stage1_dir, allow_partial=args.allow_partial)
    if stage2a_dir.is_dir():
        save_json(stage2a_dir / "validation_report.json", report)
    print_report(report)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
