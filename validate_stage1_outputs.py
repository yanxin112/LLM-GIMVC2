import argparse
import json
from datetime import datetime
from pathlib import Path

import torch


REQUIRED_FILES = [
    "y_stat.pt",
    "latent_fea.pt",
    "available_mask.pt",
    "inc_mask.pt",
    "labels.pt",
    "model.pt",
    "run_summary.json",
    "command_log.json",
]


TENSOR_FILES = {
    "y_stat": "y_stat.pt",
    "latent_fea": "latent_fea.pt",
    "available_mask": "available_mask.pt",
    "inc_mask": "inc_mask.pt",
    "labels": "labels.pt",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Validate LLM-GIMVC Stage 1 statistical path outputs.")
    parser.add_argument("--stage1-dir", required=True, help="Stage 1 output directory to validate.")
    return parser.parse_args()


def load_tensor(path):
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        value = torch.load(path, map_location="cpu")
    if not torch.is_tensor(value):
        raise TypeError(str(path) + " did not contain a torch.Tensor")
    return value


def shape_list(tensor):
    return list(tensor.shape)


def add_check(checks, name, passed, message):
    checks.append({"name": name, "passed": bool(passed), "message": message})


def mask_is_binary_or_bool(mask):
    if mask.dtype == torch.bool:
        return True
    unique_values = torch.unique(mask.detach().cpu())
    return all(value.item() in (0, 1) for value in unique_values)


def validate(stage1_dir):
    checks = []
    errors = []
    tensors = {}

    add_check(checks, "stage1_dir_exists", stage1_dir.is_dir(), str(stage1_dir))
    if not stage1_dir.is_dir():
        errors.append("Stage 1 directory does not exist: " + str(stage1_dir))

    for filename in REQUIRED_FILES:
        exists = (stage1_dir / filename).is_file()
        add_check(checks, "file_exists:" + filename, exists, filename)
        if not exists:
            errors.append("Missing required file: " + filename)

    for name, filename in TENSOR_FILES.items():
        path = stage1_dir / filename
        if not path.is_file():
            continue
        try:
            tensors[name] = load_tensor(path)
            add_check(checks, "load_tensor:" + name, True, filename)
        except Exception as exc:
            add_check(checks, "load_tensor:" + name, False, repr(exc))
            errors.append("Failed to load tensor " + filename + ": " + repr(exc))

    y_stat = tensors.get("y_stat")
    latent_fea = tensors.get("latent_fea")
    available_mask = tensors.get("available_mask")
    inc_mask = tensors.get("inc_mask")
    labels = tensors.get("labels")

    if y_stat is not None:
        passed = y_stat.ndim == 3
        add_check(checks, "shape:y_stat_is_NVD", passed, str(shape_list(y_stat)))
        if not passed:
            errors.append("y_stat must be rank 3 [N, V, D], got " + str(shape_list(y_stat)))

    if latent_fea is not None:
        passed = latent_fea.ndim == 3
        add_check(checks, "shape:latent_fea_is_NVD", passed, str(shape_list(latent_fea)))
        if not passed:
            errors.append("latent_fea must be rank 3 [N, V, D], got " + str(shape_list(latent_fea)))

    if available_mask is not None:
        passed = available_mask.ndim == 2
        add_check(checks, "shape:available_mask_is_NV", passed, str(shape_list(available_mask)))
        if not passed:
            errors.append("available_mask must be rank 2 [N, V], got " + str(shape_list(available_mask)))

    if inc_mask is not None:
        passed = inc_mask.ndim == 2
        add_check(checks, "shape:inc_mask_is_NV", passed, str(shape_list(inc_mask)))
        if not passed:
            errors.append("inc_mask must be rank 2 [N, V], got " + str(shape_list(inc_mask)))

    if labels is not None:
        passed = labels.ndim == 1
        add_check(checks, "shape:labels_is_N", passed, str(shape_list(labels)))
        if not passed:
            errors.append("labels must be rank 1 [N], got " + str(shape_list(labels)))

    if y_stat is not None and latent_fea is not None and y_stat.ndim == 3 and latent_fea.ndim == 3:
        passed = y_stat.shape == latent_fea.shape
        add_check(checks, "consistency:y_stat_latent_fea_shape_match", passed, str(shape_list(y_stat)) + " vs " + str(shape_list(latent_fea)))
        if not passed:
            errors.append("y_stat and latent_fea shapes must match, got " + str(shape_list(y_stat)) + " vs " + str(shape_list(latent_fea)))

    if available_mask is not None and inc_mask is not None and available_mask.ndim == 2 and inc_mask.ndim == 2:
        passed = available_mask.shape == inc_mask.shape
        add_check(checks, "consistency:available_mask_inc_mask_shape_match", passed, str(shape_list(available_mask)) + " vs " + str(shape_list(inc_mask)))
        if not passed:
            errors.append("available_mask and inc_mask shapes must match, got " + str(shape_list(available_mask)) + " vs " + str(shape_list(inc_mask)))

    if y_stat is not None and available_mask is not None and y_stat.ndim == 3 and available_mask.ndim == 2:
        passed = y_stat.shape[:2] == available_mask.shape
        add_check(checks, "consistency:y_stat_available_mask_NV_match", passed, str(shape_list(y_stat[:0])) + " / " + str(shape_list(available_mask)))
        if not passed:
            errors.append("available_mask [N, V] must match y_stat first two dims, got " + str(shape_list(available_mask)) + " vs " + str(shape_list(y_stat)))

    if labels is not None and y_stat is not None and labels.ndim == 1 and y_stat.ndim == 3:
        passed = labels.shape[0] == y_stat.shape[0]
        add_check(checks, "consistency:labels_N_match", passed, str(shape_list(labels)) + " vs " + str(shape_list(y_stat)))
        if not passed:
            errors.append("labels N must match y_stat N, got " + str(labels.shape[0]) + " vs " + str(y_stat.shape[0]))

    if available_mask is not None and available_mask.ndim == 2:
        passed = mask_is_binary_or_bool(available_mask)
        add_check(checks, "values:available_mask_binary_or_bool", passed, str(torch.unique(available_mask).tolist()))
        if not passed:
            errors.append("available_mask values must be 0/1 or bool, got unique values " + str(torch.unique(available_mask).tolist()))

        observed_per_sample = available_mask.float().sum(dim=1)
        passed = bool((observed_per_sample >= 1).all().item())
        add_check(checks, "values:available_mask_each_sample_observed", passed, "min observed views = " + str(float(observed_per_sample.min().item())))
        if not passed:
            errors.append("available_mask must have at least one observed view per sample")

    if y_stat is not None:
        passed = bool(torch.isfinite(y_stat).all().item())
        add_check(checks, "values:y_stat_finite", passed, "finite=" + str(passed))
        if not passed:
            errors.append("y_stat contains NaN or Inf")

    if latent_fea is not None:
        passed = bool(torch.isfinite(latent_fea).all().item())
        add_check(checks, "values:latent_fea_finite", passed, "finite=" + str(passed))
        if not passed:
            errors.append("latent_fea contains NaN or Inf")

    tensor_shapes = {name: shape_list(tensor) for name, tensor in tensors.items()}
    report = {
        "stage1_dir": str(stage1_dir),
        "created_at": datetime.now().astimezone().isoformat(),
        "passed": len(errors) == 0,
        "errors": errors,
        "tensor_shapes": tensor_shapes,
        "checks": checks,
    }
    return report


def save_json(report, path):
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2)


def save_markdown(report, path):
    lines = [
        "# Stage 1 Validation Report",
        "",
        "- Stage 1 dir: `" + report["stage1_dir"] + "`",
        "- Passed: `" + str(report["passed"]) + "`",
        "- Created at: `" + report["created_at"] + "`",
        "",
        "## Tensor Shapes",
        "",
    ]

    if report["tensor_shapes"]:
        for name, shape in report["tensor_shapes"].items():
            lines.append("- `" + name + "`: `" + str(shape) + "`")
    else:
        lines.append("- No tensors loaded.")

    lines.extend(["", "## Checks", ""])
    for check in report["checks"]:
        status = "PASS" if check["passed"] else "FAIL"
        lines.append("- `" + status + "` `" + check["name"] + "`: " + check["message"])

    if report["errors"]:
        lines.extend(["", "## Errors", ""])
        for error in report["errors"]:
            lines.append("- " + error)

    with open(path, "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")


def print_report(report):
    print("Stage 1 validation: " + ("PASS" if report["passed"] else "FAIL"))
    print("Directory: " + report["stage1_dir"])
    if report["tensor_shapes"]:
        print("Tensor shapes:")
        for name, shape in report["tensor_shapes"].items():
            print("  " + name + ": " + str(shape))
    if report["errors"]:
        print("Errors:")
        for error in report["errors"]:
            print("  - " + error)


def main():
    args = parse_args()
    stage1_dir = Path(args.stage1_dir)
    report = validate(stage1_dir)

    stage1_dir.mkdir(parents=True, exist_ok=True)
    save_json(report, stage1_dir / "stage1_validation_report.json")
    save_markdown(report, stage1_dir / "stage1_validation_report.md")
    print_report(report)

    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
