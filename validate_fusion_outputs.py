import argparse
import json
from datetime import datetime
from pathlib import Path

import torch


REQUIRED_FUSION_FILES = [
    "y_final.pt",
    "gate_weight.pt",
    "source_mask.pt",
    "eligible_mask.pt",
    "fusion_summary.json",
    "command_log.json",
]


REQUIRED_STAGE1_FILES = [
    "y_stat.pt",
    "latent_fea.pt",
    "available_mask.pt",
    "inc_mask.pt",
    "labels.pt",
]


REQUIRED_STAGE2A_FILES = [
    "y_llm.pt",
    "c_llm.pt",
    "s_cons.pt",
    "query_mask.pt",
    "run_summary.json",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Validate LLM-GIMVC Stage2B Fusion Gate outputs.")
    parser.add_argument("--fusion-dir", required=True)
    parser.add_argument("--stage1-dir", required=True)
    parser.add_argument("--stage2a-dir", required=True)
    parser.add_argument("--atol", type=float, default=1e-6)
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


def values_in_set(tensor, allowed_values):
    unique_values = torch.unique(tensor.detach().cpu())
    return all(value.item() in allowed_values for value in unique_values), unique_values.tolist()


def check_required_files(directory, filenames, label, checks, errors):
    exists = directory.is_dir()
    add_check(checks, label + "_dir_exists", exists, str(directory))
    if not exists:
        errors.append(label + " directory does not exist: " + str(directory))
        return

    for filename in filenames:
        path = directory / filename
        passed = path.is_file()
        add_check(checks, label + "_file_exists:" + filename, passed, filename)
        if not passed:
            errors.append("Missing " + label + " required file: " + filename)


def safe_max_abs_diff(left, right):
    if left.numel() == 0:
        return 0.0
    return float((left - right).abs().max().item())


def validate(fusion_dir, stage1_dir, stage2a_dir, atol=1e-6):
    checks = []
    errors = []
    warnings = []
    tensors = {}

    check_required_files(fusion_dir, REQUIRED_FUSION_FILES, "fusion", checks, errors)
    check_required_files(stage1_dir, REQUIRED_STAGE1_FILES, "stage1", checks, errors)
    check_required_files(stage2a_dir, REQUIRED_STAGE2A_FILES, "stage2a", checks, errors)

    tensor_paths = {
        "y_final": fusion_dir / "y_final.pt",
        "gate_weight": fusion_dir / "gate_weight.pt",
        "source_mask": fusion_dir / "source_mask.pt",
        "eligible_mask": fusion_dir / "eligible_mask.pt",
        "y_stat": stage1_dir / "y_stat.pt",
        "latent_fea": stage1_dir / "latent_fea.pt",
        "available_mask": stage1_dir / "available_mask.pt",
        "inc_mask": stage1_dir / "inc_mask.pt",
        "labels": stage1_dir / "labels.pt",
        "y_llm": stage2a_dir / "y_llm.pt",
        "c_llm": stage2a_dir / "c_llm.pt",
        "s_cons": stage2a_dir / "s_cons.pt",
        "query_mask": stage2a_dir / "query_mask.pt",
    }

    for name, path in tensor_paths.items():
        if not path.is_file():
            continue
        try:
            tensors[name] = load_tensor(path)
            add_check(checks, "load_tensor:" + name, True, str(path))
        except Exception as exc:
            add_check(checks, "load_tensor:" + name, False, repr(exc))
            errors.append("Failed to load tensor " + name + ": " + repr(exc))

    fusion_summary = None
    summary_path = fusion_dir / "fusion_summary.json"
    if summary_path.is_file():
        try:
            fusion_summary = load_json(summary_path)
            add_check(checks, "load_fusion_summary", True, str(summary_path))
        except Exception as exc:
            add_check(checks, "load_fusion_summary", False, repr(exc))
            errors.append("Failed to load fusion_summary.json: " + repr(exc))

    y_final = tensors.get("y_final")
    gate_weight = tensors.get("gate_weight")
    source_mask = tensors.get("source_mask")
    eligible_mask = tensors.get("eligible_mask")
    y_stat = tensors.get("y_stat")
    latent_fea = tensors.get("latent_fea")
    available_mask = tensors.get("available_mask")
    labels = tensors.get("labels")
    y_llm = tensors.get("y_llm")
    query_mask = tensors.get("query_mask")

    if y_final is not None and y_stat is not None and latent_fea is not None and y_llm is not None:
        passed = y_final.shape == y_stat.shape == latent_fea.shape == y_llm.shape
        add_check(
            checks,
            "shape:y_final_y_stat_latent_fea_y_llm_match",
            passed,
            str(shape_list(y_final)) + " / " + str(shape_list(y_stat)) + " / " + str(shape_list(latent_fea)) + " / " + str(shape_list(y_llm)),
        )
        if not passed:
            errors.append("y_final.shape must equal y_stat.shape, latent_fea.shape, and y_llm.shape")

    if gate_weight is not None and source_mask is not None and eligible_mask is not None and available_mask is not None:
        passed = gate_weight.shape == source_mask.shape == eligible_mask.shape == available_mask.shape
        add_check(
            checks,
            "shape:gate_source_eligible_available_match",
            passed,
            str(shape_list(gate_weight)) + " / " + str(shape_list(available_mask)),
        )
        if not passed:
            errors.append("gate_weight, source_mask, eligible_mask, and available_mask shapes must match")

    if labels is not None and y_final is not None:
        passed = labels.ndim == 1 and y_final.ndim == 3 and labels.shape[0] == y_final.shape[0]
        add_check(checks, "shape:labels_N_match", passed, str(shape_list(labels)))
        if not passed:
            errors.append("labels must be [N] and match fusion tensors")

    if y_final is not None:
        passed = bool(torch.isfinite(y_final).all().item())
        add_check(checks, "finite:y_final", passed, "finite=" + str(passed))
        if not passed:
            errors.append("y_final contains NaN or Inf")

    if gate_weight is not None:
        finite = bool(torch.isfinite(gate_weight).all().item())
        add_check(checks, "finite:gate_weight", finite, "finite=" + str(finite))
        if not finite:
            errors.append("gate_weight contains NaN or Inf")
        if finite:
            passed = bool(((gate_weight >= 0) & (gate_weight <= 1)).all().item())
            add_check(
                checks,
                "range:gate_weight_0_1",
                passed,
                "min=" + str(float(gate_weight.min().item())) + ", max=" + str(float(gate_weight.max().item())),
            )
            if not passed:
                errors.append("gate_weight must be in [0,1]")

    if source_mask is not None:
        passed, unique_values = values_in_set(source_mask, {0, 1, 2})
        add_check(checks, "values:source_mask_0_1_2", passed, str(unique_values))
        if not passed:
            errors.append("source_mask may only contain 0, 1, or 2")

    if eligible_mask is not None:
        passed = is_binary_tensor(eligible_mask)
        add_check(checks, "values:eligible_mask_binary", passed, str(torch.unique(eligible_mask).tolist()))
        if not passed:
            errors.append("eligible_mask must be binary 0/1 or bool")

    if available_mask is not None:
        passed = is_binary_tensor(available_mask)
        add_check(checks, "values:available_mask_binary", passed, str(torch.unique(available_mask).tolist()))
        if not passed:
            errors.append("available_mask must be binary 0/1 or bool")

    if available_mask is not None and query_mask is not None and eligible_mask is not None:
        expected = (1 - available_mask.to(torch.int64)) * query_mask.to(torch.int64)
        passed = torch.equal(eligible_mask.to(torch.int64), expected)
        add_check(checks, "values:eligible_mask_matches_protocol", passed, "eligible_sum=" + str(int(eligible_mask.sum().item())))
        if not passed:
            errors.append("eligible_mask must equal (1 - available_mask) * query_mask")

    if y_final is not None and latent_fea is not None and available_mask is not None and source_mask is not None:
        observed = available_mask.to(torch.int64) == 1
        observed_count = int(observed.sum().item())
        if observed_count > 0:
            max_diff = safe_max_abs_diff(y_final[observed], latent_fea[observed])
            passed = max_diff <= atol
            add_check(checks, "observed:y_final_equals_latent_fea", passed, "count=" + str(observed_count) + ", max_abs_diff=" + str(max_diff))
            if not passed:
                errors.append("Observed views must keep y_final equal to latent_fea")

            passed = bool((source_mask[observed].to(torch.int64) == 0).all().item())
            add_check(checks, "observed:source_mask_zero", passed, "count=" + str(observed_count))
            if not passed:
                errors.append("Observed views must have source_mask=0")
        else:
            warnings.append("No observed entries found; observed view checks were vacuous")

    if y_final is not None and latent_fea is not None and available_mask is not None and source_mask is not None:
        missing = available_mask.to(torch.int64) == 0
        missing_count = int(missing.sum().item())
        if missing_count > 0:
            source_values_ok = bool(((source_mask[missing].to(torch.int64) == 1) | (source_mask[missing].to(torch.int64) == 2)).all().item())
            add_check(checks, "missing:source_mask_1_or_2", source_values_ok, "count=" + str(missing_count))
            if not source_values_ok:
                errors.append("Missing views must have source_mask=1 or source_mask=2")

            per_entry_diff = (y_final[missing] - latent_fea[missing]).abs().amax(dim=1)
            direct_latent_count = int((per_entry_diff <= atol).sum().item())
            passed = direct_latent_count == 0
            add_check(checks, "missing:not_direct_latent_fea", passed, "count=" + str(missing_count) + ", direct_latent_count=" + str(direct_latent_count))
            if not passed:
                errors.append("Missing views must not directly use latent_fea")
        else:
            warnings.append("No missing entries found; missing view checks were vacuous")

    if fusion_summary is not None:
        passed = fusion_summary.get("stage") == "stage2b_fusion_gate"
        add_check(checks, "summary:stage", passed, str(fusion_summary.get("stage")))
        if not passed:
            errors.append("fusion_summary stage must be stage2b_fusion_gate")

        passed = fusion_summary.get("safe_for_clustering") is True
        add_check(checks, "summary:safe_for_clustering_true", passed, str(fusion_summary.get("safe_for_clustering")))
        if not passed:
            errors.append("fusion_summary safe_for_clustering must be true")

        passed = fusion_summary.get("debug_only") is False
        add_check(checks, "summary:debug_only_false", passed, str(fusion_summary.get("debug_only")))
        if not passed:
            errors.append("fusion_summary debug_only must be false")

    report = {
        "stage": "stage2b_fusion_validation",
        "fusion_dir": str(fusion_dir),
        "stage1_dir": str(stage1_dir),
        "stage2a_dir": str(stage2a_dir),
        "created_at": datetime.now().astimezone().isoformat(),
        "passed": len(errors) == 0,
        "warnings": warnings,
        "errors": errors,
        "tensor_shapes": {name: shape_list(tensor) for name, tensor in tensors.items()},
        "checks": checks,
    }
    return report


def print_report(report):
    print("Stage2B Fusion validation: " + ("PASS" if report["passed"] else "FAIL"))
    print("Fusion dir: " + report["fusion_dir"])
    print("Stage1 dir: " + report["stage1_dir"])
    print("Stage2A dir: " + report["stage2a_dir"])
    for warning in report["warnings"]:
        print("WARNING: " + warning)
    if report["errors"]:
        print("Errors:")
        for error in report["errors"]:
            print("  - " + error)


def main():
    args = parse_args()
    fusion_dir = Path(args.fusion_dir)
    stage1_dir = Path(args.stage1_dir)
    stage2a_dir = Path(args.stage2a_dir)
    report = validate(fusion_dir, stage1_dir, stage2a_dir, atol=args.atol)
    if fusion_dir.is_dir():
        save_json(fusion_dir / "validation_report.json", report)
    print_report(report)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
