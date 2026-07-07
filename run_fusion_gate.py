import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import torch


REQUIRED_STAGE1_FILES = [
    "y_stat.pt",
    "latent_fea.pt",
    "available_mask.pt",
    "inc_mask.pt",
    "labels.pt",
    "run_summary.json",
]


REQUIRED_STAGE2A_FILES = [
    "y_llm.pt",
    "c_llm.pt",
    "s_cons.pt",
    "query_mask.pt",
    "run_summary.json",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Run LLM-GIMVC Stage 2B heuristic Fusion Gate.")
    parser.add_argument("--dataset", type=str, default="BDGP")
    parser.add_argument("--missing-rate", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stage1-dir", required=True)
    parser.add_argument("--stage2a-dir", required=True)
    parser.add_argument("--gate-mode", choices=["heuristic", "mlp"], default="heuristic")
    parser.add_argument("--abstention-threshold", type=float, default=0.3)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--output-root", type=str, default="outputs/fusion_gate")
    parser.add_argument(
        "--allow-partial-stage2a",
        action="store_true",
        help="Allow partial Stage2A input for debug only. Output will not be safe for clustering.",
    )
    return parser.parse_args()


def resolve_device(device_name):
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA is not available; falling back to cpu.")
        return torch.device("cpu")
    return torch.device(device_name)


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
    return Path(args.output_root) / args.dataset / missing_dir_name(args.missing_rate) / ("seed_" + str(args.seed)) / args.gate_mode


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


def check_required_files(directory, filenames, label):
    missing = [name for name in filenames if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing " + label + " required files: " + ", ".join(missing))


def mask_is_binary(mask):
    if mask.dtype == torch.bool:
        return True
    unique_values = torch.unique(mask.detach().cpu())
    return all(value.item() in (0, 1) for value in unique_values)


def finite_or_raise(name, tensor):
    if not torch.isfinite(tensor).all().item():
        raise ValueError(name + " contains NaN or Inf")


def range_or_raise(name, tensor, low=0.0, high=1.0):
    if not bool(((tensor >= low) & (tensor <= high)).all().item()):
        raise ValueError(name + " must be in [" + str(low) + "," + str(high) + "]")


def validate_stage2a_safety(stage2a_summary, allow_partial):
    required = ["is_partial", "safe_for_fusion", "max_samples"]
    missing = [key for key in required if key not in stage2a_summary]
    if missing:
        raise RuntimeError(
            "Stage2A run_summary.json is missing required safety fields: "
            + ", ".join(missing)
            + ". Re-run Stage2A with the current run_llm_semantic_path.py."
        )

    is_partial = bool(stage2a_summary["is_partial"])
    safe_for_fusion = bool(stage2a_summary["safe_for_fusion"])
    if (is_partial or not safe_for_fusion) and not allow_partial:
        raise RuntimeError(
            "Refusing partial or unsafe Stage2A input. "
            "Use a full Stage2A run, or pass --allow-partial-stage2a for debug-only fusion."
        )

    return is_partial or not safe_for_fusion


def validate_inputs(stage1, stage2a):
    y_stat = stage1["y_stat"]
    latent_fea = stage1["latent_fea"]
    available_mask = stage1["available_mask"]
    inc_mask = stage1["inc_mask"]
    labels = stage1["labels"]
    y_llm = stage2a["y_llm"]
    c_llm = stage2a["c_llm"]
    s_cons = stage2a["s_cons"]
    query_mask = stage2a["query_mask"]

    if y_stat.ndim != 3:
        raise ValueError("y_stat must be [N,V,D], got " + str(shape_list(y_stat)))
    if latent_fea.ndim != 3:
        raise ValueError("latent_fea must be [N,V,D], got " + str(shape_list(latent_fea)))
    if y_llm.ndim != 3:
        raise ValueError("y_llm must be [N,V,D], got " + str(shape_list(y_llm)))
    if y_stat.shape != latent_fea.shape or y_stat.shape != y_llm.shape:
        raise ValueError(
            "y_stat, latent_fea, and y_llm shapes must match: "
            + str(shape_list(y_stat))
            + " / "
            + str(shape_list(latent_fea))
            + " / "
            + str(shape_list(y_llm))
        )

    expected_mask_shape = y_stat.shape[:2]
    for name, tensor in [
        ("available_mask", available_mask),
        ("inc_mask", inc_mask),
        ("c_llm", c_llm),
        ("s_cons", s_cons),
        ("query_mask", query_mask),
    ]:
        if tensor.ndim != 2 or tensor.shape != expected_mask_shape:
            raise ValueError(name + " must be [N,V] matching latent tensors, got " + str(shape_list(tensor)))

    if labels.ndim != 1 or labels.shape[0] != y_stat.shape[0]:
        raise ValueError("labels must be [N] and match latent tensors, got " + str(shape_list(labels)))

    if not mask_is_binary(available_mask):
        raise ValueError("available_mask must contain only 0/1 or bool values")
    if not mask_is_binary(inc_mask):
        raise ValueError("inc_mask must contain only 0/1 or bool values")
    if not mask_is_binary(query_mask):
        raise ValueError("query_mask must contain only 0/1 or bool values")

    available_int = available_mask.to(torch.int64)
    if not torch.equal(inc_mask.to(torch.int64), available_int):
        raise ValueError("inc_mask must match available_mask for current Stage1 protocol")
    if not torch.equal(query_mask.to(torch.int64), 1 - available_int):
        raise ValueError("query_mask must equal 1 - available_mask")

    if not bool((available_int.sum(dim=1) >= 1).all().item()):
        raise ValueError("Every sample must have at least one observed view")

    for name, tensor in [
        ("y_stat", y_stat),
        ("latent_fea", latent_fea),
        ("y_llm", y_llm),
        ("c_llm", c_llm),
        ("s_cons", s_cons),
    ]:
        finite_or_raise(name, tensor)

    range_or_raise("c_llm", c_llm.float())
    range_or_raise("s_cons", s_cons.float())


def get_git_commit(repo_dir):
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return None


def command_log(args, device_used, output_dir, created_at):
    return {
        "argv": sys.argv,
        "command": subprocess.list2cmdline([sys.executable] + sys.argv),
        "created_at": created_at,
        "output_dir": str(output_dir),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "device_requested": args.device,
        "device_used": str(device_used),
        "git_commit": get_git_commit(Path(__file__).resolve().parent),
    }


def run_heuristic_fusion(stage1, stage2a, abstention_threshold, device):
    y_stat = stage1["y_stat"].to(device).float()
    latent_fea = stage1["latent_fea"].to(device).float()
    available_mask = stage1["available_mask"].to(device).to(torch.int64)
    y_llm = stage2a["y_llm"].to(device).float()
    c_llm = stage2a["c_llm"].to(device).float()
    s_cons = stage2a["s_cons"].to(device).float()
    query_mask = stage2a["query_mask"].to(device).to(torch.int64)

    observed_mask = available_mask == 1
    missing_mask = available_mask == 0
    eligible_mask = ((1 - available_mask) * query_mask).to(torch.int64)
    eligible_bool = eligible_mask == 1

    raw_weight = torch.clamp(c_llm * s_cons, min=0.0, max=1.0)
    gate_weight = torch.where(c_llm >= float(abstention_threshold), raw_weight, torch.zeros_like(raw_weight))
    gate_weight = torch.where(eligible_bool, gate_weight, torch.zeros_like(gate_weight))

    y_final = gate_weight.unsqueeze(-1) * y_llm + (1.0 - gate_weight).unsqueeze(-1) * y_stat
    y_final = torch.where(observed_mask.unsqueeze(-1), latent_fea, y_final)

    source_mask = torch.zeros_like(available_mask, dtype=torch.int64)
    source_mask = torch.where(missing_mask, torch.ones_like(source_mask), source_mask)
    source_mask = torch.where(eligible_bool & (gate_weight > 0), torch.full_like(source_mask, 2), source_mask)

    finite_or_raise("y_final", y_final)
    finite_or_raise("gate_weight", gate_weight)
    range_or_raise("gate_weight", gate_weight)

    return {
        "y_final": y_final.detach().cpu(),
        "gate_weight": gate_weight.detach().cpu(),
        "source_mask": source_mask.detach().cpu(),
        "eligible_mask": eligible_mask.detach().cpu(),
    }


def main():
    args = parse_args()
    if args.gate_mode == "mlp":
        raise NotImplementedError("Training-based MLP gate is reserved for future work. Use --gate-mode heuristic.")
    if not 0.0 <= args.abstention_threshold <= 1.0:
        raise ValueError("--abstention-threshold must be in [0,1]")

    stage1_dir = Path(args.stage1_dir)
    stage2a_dir = Path(args.stage2a_dir)
    output_dir = output_dir_for(args)
    device = resolve_device(args.device)
    created_at = datetime.now().astimezone().isoformat()

    check_required_files(stage1_dir, REQUIRED_STAGE1_FILES, "Stage1")
    check_required_files(stage2a_dir, REQUIRED_STAGE2A_FILES, "Stage2A")

    stage1_summary = load_json(stage1_dir / "run_summary.json")
    stage2a_summary = load_json(stage2a_dir / "run_summary.json")
    debug_only = validate_stage2a_safety(stage2a_summary, args.allow_partial_stage2a)

    stage1 = {
        "y_stat": load_tensor(stage1_dir / "y_stat.pt"),
        "latent_fea": load_tensor(stage1_dir / "latent_fea.pt"),
        "available_mask": load_tensor(stage1_dir / "available_mask.pt"),
        "inc_mask": load_tensor(stage1_dir / "inc_mask.pt"),
        "labels": load_tensor(stage1_dir / "labels.pt"),
    }
    stage2a = {
        "y_llm": load_tensor(stage2a_dir / "y_llm.pt"),
        "c_llm": load_tensor(stage2a_dir / "c_llm.pt"),
        "s_cons": load_tensor(stage2a_dir / "s_cons.pt"),
        "query_mask": load_tensor(stage2a_dir / "query_mask.pt"),
    }
    validate_inputs(stage1, stage2a)

    outputs = run_heuristic_fusion(stage1, stage2a, args.abstention_threshold, device)
    y_final = outputs["y_final"]
    gate_weight = outputs["gate_weight"]
    source_mask = outputs["source_mask"]
    eligible_mask = outputs["eligible_mask"]
    available_mask = stage1["available_mask"].to(torch.int64)

    num_observed_entries = int((available_mask == 1).sum().item())
    num_missing_entries = int((available_mask == 0).sum().item())
    num_fused_entries = int((source_mask == 2).sum().item())
    num_stat_fallback_entries = int((source_mask == 1).sum().item())
    safe_for_clustering = not debug_only

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(y_final, output_dir / "y_final.pt")
    torch.save(gate_weight, output_dir / "gate_weight.pt")
    torch.save(source_mask, output_dir / "source_mask.pt")
    torch.save(eligible_mask, output_dir / "eligible_mask.pt")

    tensor_shapes = {
        "y_final": shape_list(y_final),
        "gate_weight": shape_list(gate_weight),
        "source_mask": shape_list(source_mask),
        "eligible_mask": shape_list(eligible_mask),
        "y_stat": shape_list(stage1["y_stat"]),
        "latent_fea": shape_list(stage1["latent_fea"]),
        "available_mask": shape_list(stage1["available_mask"]),
        "inc_mask": shape_list(stage1["inc_mask"]),
        "labels": shape_list(stage1["labels"]),
        "y_llm": shape_list(stage2a["y_llm"]),
        "c_llm": shape_list(stage2a["c_llm"]),
        "s_cons": shape_list(stage2a["s_cons"]),
        "query_mask": shape_list(stage2a["query_mask"]),
    }

    fusion_summary = {
        "stage": "stage2b_fusion_gate",
        "dataset": args.dataset,
        "missing_rate": args.missing_rate,
        "missing_rate_percent": missing_rate_percent(args.missing_rate),
        "seed": args.seed,
        "stage1_dir": str(stage1_dir),
        "stage2a_dir": str(stage2a_dir),
        "output_dir": str(output_dir),
        "gate_mode": args.gate_mode,
        "abstention_threshold": args.abstention_threshold,
        "tensor_shapes": tensor_shapes,
        "num_observed_entries": num_observed_entries,
        "num_missing_entries": num_missing_entries,
        "num_fused_entries": num_fused_entries,
        "num_stat_fallback_entries": num_stat_fallback_entries,
        "debug_only": bool(debug_only),
        "safe_for_clustering": bool(safe_for_clustering),
        "source_mask_semantics": "0=observed_latent_fea, 1=statistical_fallback_y_stat, 2=fused_y_llm_y_stat",
        "eligible_mask_semantics": "1=missing view with query_mask=1, 0=observed or not queried",
        "gate_weight_semantics": "w=c_llm*s_cons for eligible entries unless c_llm is below abstention_threshold; observed and fallback entries have w=0",
        "stage1_summary_stage": stage1_summary.get("stage"),
        "stage2a_summary_stage": stage2a_summary.get("stage"),
        "stage2a_is_partial": stage2a_summary.get("is_partial"),
        "stage2a_safe_for_fusion": stage2a_summary.get("safe_for_fusion"),
        "stage2a_max_samples": stage2a_summary.get("max_samples"),
        "device_requested": args.device,
        "device_used": str(device),
        "created_at": created_at,
    }
    save_json(output_dir / "fusion_summary.json", fusion_summary)
    save_json(output_dir / "command_log.json", command_log(args, device, output_dir, created_at))

    print("Stage2B Fusion Gate exported to " + str(output_dir))
    print("y_final shape: " + str(tensor_shapes["y_final"]))
    print("gate_weight shape: " + str(tensor_shapes["gate_weight"]))
    print("num fused entries: " + str(num_fused_entries))
    print("num statistical fallback entries: " + str(num_stat_fallback_entries))
    print("safe_for_clustering: " + str(safe_for_clustering))


if __name__ == "__main__":
    main()
