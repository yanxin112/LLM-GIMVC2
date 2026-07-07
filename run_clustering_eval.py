import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from stage3_eval_utils import build_representation
from stage3_eval_utils import infer_num_classes
from stage3_eval_utils import load_tensor
from stage3_eval_utils import run_kmeans_eval
from stage3_eval_utils import save_json


REQUIRED_FUSION_FILES = [
    "y_final.pt",
    "fusion_summary.json",
]


REQUIRED_STAGE1_FILES = [
    "labels.pt",
    "run_summary.json",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Run LLM-GIMVC Stage3A KMeans-only clustering evaluation.")
    parser.add_argument("--dataset", type=str, default="BDGP")
    parser.add_argument("--missing-rate", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fusion-dir", required=True)
    parser.add_argument("--stage1-dir", required=True)
    parser.add_argument("--representation", choices=["mean", "sum", "concat"], default="mean")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output-root", type=str, default="results/stage3_clustering_eval")
    parser.add_argument(
        "--allow-debug-fusion",
        action="store_true",
        help="Allow fusion outputs marked debug_only or unsafe for clustering. Summary will record debug_only_used=true.",
    )
    return parser.parse_args()


def missing_dir_name(missing_rate):
    percent = missing_rate * 100
    if abs(percent - round(percent)) < 1e-8:
        return "missing_" + str(int(round(percent)))
    return "missing_" + ("%.4f" % percent).rstrip("0").rstrip(".").replace(".", "p")


def missing_rate_percent(missing_rate):
    percent = missing_rate * 100
    if abs(percent - round(percent)) < 1e-8:
        return int(round(percent))
    return float(("%.4f" % percent).rstrip("0").rstrip("."))


def output_dir_for(args):
    return (
        Path(args.output_root)
        / args.dataset
        / missing_dir_name(args.missing_rate)
        / ("seed_" + str(args.seed))
        / "fusion"
        / args.representation
    )


def load_json(path):
    with open(path, "r", encoding="utf-8") as fp:
        return json.load(fp)


def check_required_files(directory, filenames, label):
    missing = [name for name in filenames if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing " + label + " required files: " + ", ".join(missing))


def validate_fusion_summary(fusion_summary, allow_debug_fusion):
    if fusion_summary.get("stage") != "stage2b_fusion_gate":
        raise ValueError("fusion_summary.json stage must be stage2b_fusion_gate")

    if "debug_only" not in fusion_summary:
        raise RuntimeError("fusion_summary.json missing required safety field: debug_only")
    if "safe_for_clustering" not in fusion_summary:
        raise RuntimeError("fusion_summary.json missing required safety field: safe_for_clustering")

    debug_only = bool(fusion_summary.get("debug_only"))
    safe_for_clustering = bool(fusion_summary.get("safe_for_clustering"))
    debug_only_used = False

    if debug_only and not allow_debug_fusion:
        raise RuntimeError("Refusing debug-only fusion output. Pass --allow-debug-fusion for diagnostic use only.")
    if not safe_for_clustering and not allow_debug_fusion:
        raise RuntimeError("Refusing fusion output with safe_for_clustering=false. Pass --allow-debug-fusion for diagnostic use only.")

    if debug_only or not safe_for_clustering:
        debug_only_used = True

    return debug_only_used


def validate_tensors(y_final, labels):
    if y_final.ndim != 3:
        raise ValueError("y_final must have shape [N,V,D], got " + str(list(y_final.shape)))
    if labels.ndim != 1:
        raise ValueError("labels must have shape [N], got " + str(list(labels.shape)))
    if y_final.shape[0] != labels.shape[0]:
        raise ValueError("y_final N and labels N differ: " + str(y_final.shape[0]) + " vs " + str(labels.shape[0]))


def sklearn_version():
    try:
        import sklearn

        return sklearn.__version__
    except Exception as exc:
        return "unavailable: " + repr(exc)


def command_log(args, output_dir, created_at):
    return {
        "argv": sys.argv,
        "command": subprocess.list2cmdline([sys.executable] + sys.argv),
        "created_at": created_at,
        "output_dir": str(output_dir),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "sklearn_version": sklearn_version(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "device_requested": args.device,
    }


def main():
    args = parse_args()
    fusion_dir = Path(args.fusion_dir)
    stage1_dir = Path(args.stage1_dir)
    output_dir = output_dir_for(args)
    created_at = datetime.now().astimezone().isoformat()

    check_required_files(fusion_dir, REQUIRED_FUSION_FILES, "fusion")
    check_required_files(stage1_dir, REQUIRED_STAGE1_FILES, "Stage1")

    fusion_summary = load_json(fusion_dir / "fusion_summary.json")
    stage1_summary = load_json(stage1_dir / "run_summary.json")
    debug_only_used = validate_fusion_summary(fusion_summary, args.allow_debug_fusion)

    y_final = load_tensor(fusion_dir / "y_final.pt")
    labels = load_tensor(stage1_dir / "labels.pt")
    validate_tensors(y_final, labels)

    representation = build_representation(y_final, args.representation)
    num_classes = infer_num_classes(labels)
    metrics, pred_labels = run_kmeans_eval(
        representation,
        labels,
        num_classes=num_classes,
        seed=args.seed,
        return_pred=True,
    )

    provider_info_available = "stage2a_provider" in fusion_summary or "provider" in fusion_summary
    safe_for_paper = False
    safe_for_paper_reason = (
        "KMeans-only diagnostic evaluation; Stage2A provider/mock provenance is not confirmed by "
        "the Stage2B fusion artifact, and current Stage2A output may be mock."
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "metrics.json", metrics)
    np.save(output_dir / "pred_labels.npy", np.asarray(pred_labels, dtype=np.int64))

    summary = {
        "stage": "stage3a_clustering_eval",
        "dataset": args.dataset,
        "missing_rate": args.missing_rate,
        "missing_rate_percent": missing_rate_percent(args.missing_rate),
        "seed": args.seed,
        "fusion_dir": str(fusion_dir),
        "stage1_dir": str(stage1_dir),
        "output_dir": str(output_dir),
        "representation": args.representation,
        "input_shape": list(y_final.shape),
        "rep_shape": list(representation.shape),
        "labels_shape": list(labels.shape),
        "num_classes": int(num_classes),
        "metrics": metrics,
        "debug_only_used": bool(debug_only_used),
        "allow_debug_fusion": bool(args.allow_debug_fusion),
        "safe_for_paper": bool(safe_for_paper),
        "safe_for_paper_reason": safe_for_paper_reason,
        "provider_info_available_in_fusion_summary": bool(provider_info_available),
        "note": "KMeans-only diagnostic evaluation",
        "labels_used_for_training": False,
        "labels_used_for_cluster_count_and_metrics": True,
        "fusion_summary_stage": fusion_summary.get("stage"),
        "fusion_safe_for_clustering": fusion_summary.get("safe_for_clustering"),
        "fusion_debug_only": fusion_summary.get("debug_only"),
        "stage1_summary_stage": stage1_summary.get("stage"),
        "created_at": created_at,
    }
    save_json(output_dir / "clustering_summary.json", summary)
    save_json(output_dir / "command_log.json", command_log(args, output_dir, created_at))

    print("Stage3A clustering evaluation: PASS")
    print("Output dir: " + str(output_dir))
    print("input_shape: " + str(summary["input_shape"]))
    print("rep_shape: " + str(summary["rep_shape"]))
    for key in ["ACC", "NMI", "ARI", "Purity"]:
        print(key + ": " + ("%.6f" % metrics[key]))
    print("safe_for_paper: " + str(safe_for_paper))


if __name__ == "__main__":
    main()
