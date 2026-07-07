import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F


REQUIRED_STAGE1_FILES = [
    "y_stat.pt",
    "latent_fea.pt",
    "available_mask.pt",
    "inc_mask.pt",
    "labels.pt",
    "run_summary.json",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Run LLM-GIMVC Stage 2A mock LLM semantic path.")
    parser.add_argument("--dataset", type=str, default="BDGP")
    parser.add_argument("--missing-rate", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stage1-dir", required=True)
    parser.add_argument("--provider", choices=["mock"], default="mock")
    parser.add_argument("--embedding-provider", choices=["mock"], default="mock")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--output-root", type=str, default="outputs/llm_semantic_path")
    parser.add_argument("--max-samples", type=int, default=None)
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
    base = Path(args.output_root) / args.dataset / missing_dir_name(args.missing_rate) / ("seed_" + str(args.seed))
    if args.max_samples is not None:
        return base / ("partial_max_samples_" + str(args.max_samples))
    return base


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


def check_required_files(stage1_dir):
    missing = [name for name in REQUIRED_STAGE1_FILES if not (stage1_dir / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing Stage 1 required files: " + ", ".join(missing))


def mask_is_binary(mask):
    if mask.dtype == torch.bool:
        return True
    unique_values = torch.unique(mask.detach().cpu())
    return all(value.item() in (0, 1) for value in unique_values)


def validate_inputs(y_stat, latent_fea, available_mask, inc_mask, labels):
    if y_stat.ndim != 3:
        raise ValueError("y_stat must be [N,V,D], got " + str(shape_list(y_stat)))
    if latent_fea.ndim != 3:
        raise ValueError("latent_fea must be [N,V,D], got " + str(shape_list(latent_fea)))
    if available_mask.ndim != 2:
        raise ValueError("available_mask must be [N,V], got " + str(shape_list(available_mask)))
    if inc_mask.ndim != 2:
        raise ValueError("inc_mask must be [N,V], got " + str(shape_list(inc_mask)))
    if labels.ndim != 1:
        raise ValueError("labels must be [N], got " + str(shape_list(labels)))
    if y_stat.shape != latent_fea.shape:
        raise ValueError("y_stat and latent_fea shapes differ: " + str(shape_list(y_stat)) + " vs " + str(shape_list(latent_fea)))
    if available_mask.shape != y_stat.shape[:2]:
        raise ValueError("available_mask shape must match [N,V], got " + str(shape_list(available_mask)))
    if inc_mask.shape != available_mask.shape:
        raise ValueError("inc_mask shape must match available_mask, got " + str(shape_list(inc_mask)))
    if labels.shape[0] != y_stat.shape[0]:
        raise ValueError("labels N must match tensors N, got " + str(labels.shape[0]) + " vs " + str(y_stat.shape[0]))
    if not mask_is_binary(available_mask):
        raise ValueError("available_mask must contain only 0/1 or bool values")
    if not torch.equal(available_mask.to(torch.int64), inc_mask.to(torch.int64)):
        raise ValueError("inc_mask must match available_mask for current Stage 1 protocol")
    if not bool((available_mask.float().sum(dim=1) >= 1).all().item()):
        raise ValueError("Every sample must have at least one observed view")
    if not torch.isfinite(y_stat).all().item():
        raise ValueError("y_stat contains NaN or Inf")
    if not torch.isfinite(latent_fea).all().item():
        raise ValueError("latent_fea contains NaN or Inf")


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


def command_log(args, device_used, created_at):
    return {
        "argv": sys.argv,
        "command": subprocess.list2cmdline([sys.executable] + sys.argv),
        "created_at": created_at,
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


def stable_unit_vector(text, dim, seed):
    values = []
    counter = 0
    while len(values) < dim:
        payload = (str(seed) + "|" + text + "|" + str(counter)).encode("utf-8")
        digest = hashlib.sha256(payload).digest()
        for idx in range(0, len(digest), 4):
            chunk = digest[idx:idx + 4]
            if len(chunk) == 4:
                integer = int.from_bytes(chunk, byteorder="little", signed=False)
                values.append((integer / 4294967295.0) * 2.0 - 1.0)
                if len(values) == dim:
                    break
        counter += 1
    vec = torch.tensor(values, dtype=torch.float32)
    return F.normalize(vec, dim=0, eps=1e-12)


def mock_llm_record(dataset, seed, sample_index, view_index, observed_views):
    prompt = (
        "Dataset={dataset}; sample={sample}; missing_view={view}; observed_views={observed}. "
        "Provide a mock semantic recovery summary."
    ).format(
        dataset=dataset,
        sample=sample_index,
        view=view_index,
        observed=",".join(str(v) for v in observed_views),
    )
    response_text = (
        "mock semantic recovery for dataset={dataset} sample={sample} missing_view={view} seed={seed}"
    ).format(dataset=dataset, sample=sample_index, view=view_index, seed=seed)
    return {
        "sample_index": int(sample_index),
        "view_index": int(view_index),
        "provider": "mock",
        "prompt": prompt,
        "response_text": response_text,
        "confidence": 0.7,
    }


def mock_embedding(response_text, dim, seed):
    return stable_unit_vector(response_text, dim, seed)


def observed_mean_for_sample(latent_fea, available_mask, sample_index):
    observed = torch.nonzero(available_mask[sample_index] > 0, as_tuple=False).flatten()
    return latent_fea[sample_index, observed].mean(dim=0), observed


def cosine_consistency(y_llm, observed_mean):
    score = F.cosine_similarity(y_llm.unsqueeze(0), observed_mean.unsqueeze(0), dim=1).squeeze(0)
    return torch.clamp((score + 1.0) / 2.0, min=0.0, max=1.0)


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as fp:
        for record in records:
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    args = parse_args()
    stage1_dir = Path(args.stage1_dir)
    output_dir = output_dir_for(args)
    device = resolve_device(args.device)
    created_at = datetime.now().astimezone().isoformat()

    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max-samples must be positive when provided")

    check_required_files(stage1_dir)
    y_stat = load_tensor(stage1_dir / "y_stat.pt")
    latent_fea = load_tensor(stage1_dir / "latent_fea.pt")
    available_mask = load_tensor(stage1_dir / "available_mask.pt")
    inc_mask = load_tensor(stage1_dir / "inc_mask.pt")
    labels = load_tensor(stage1_dir / "labels.pt")
    stage1_summary = load_json(stage1_dir / "run_summary.json")

    validate_inputs(y_stat, latent_fea, available_mask, inc_mask, labels)
    if not stage1_summary.get("safe_for_stage2a", False):
        raise ValueError("Stage 1 run_summary.json does not declare safe_for_stage2a=true")

    y_stat = y_stat.to(device)
    latent_fea = latent_fea.to(device)
    available_mask = available_mask.to(device)
    inc_mask = inc_mask.to(device)

    num_samples, num_views, embedding_dim = y_stat.shape
    process_samples = num_samples if args.max_samples is None else min(args.max_samples, num_samples)
    is_partial = args.max_samples is not None

    query_mask = (1 - available_mask.to(torch.int64)).to(torch.int64)
    y_llm = latent_fea.clone()
    c_llm = torch.zeros((num_samples, num_views), dtype=torch.float32, device=device)
    s_cons = torch.ones((num_samples, num_views), dtype=torch.float32, device=device)

    # Full-shape partial outputs use y_stat fallback for unprocessed missing views.
    if is_partial and process_samples < num_samples:
        missing = query_mask.bool()
        y_llm[missing] = y_stat[missing]
        s_cons[missing] = 0.0

    records = []
    processed_queries = 0
    total_query_targets = int(query_mask.sum().item())

    for sample_index in range(process_samples):
        observed_mean, observed_views = observed_mean_for_sample(latent_fea, available_mask, sample_index)
        for view_index in range(num_views):
            if int(query_mask[sample_index, view_index].item()) != 1:
                continue
            record = mock_llm_record(
                args.dataset,
                args.seed,
                sample_index,
                view_index,
                observed_views.detach().cpu().tolist(),
            )
            embedding = mock_embedding(record["response_text"], embedding_dim, args.seed).to(device)
            y_llm[sample_index, view_index] = embedding
            c_llm[sample_index, view_index] = float(record["confidence"])
            s_cons[sample_index, view_index] = cosine_consistency(embedding, observed_mean)
            records.append(record)
            processed_queries += 1

    if not torch.isfinite(y_llm).all().item():
        raise ValueError("y_llm contains NaN or Inf")
    if not torch.isfinite(c_llm).all().item():
        raise ValueError("c_llm contains NaN or Inf")
    if not torch.isfinite(s_cons).all().item():
        raise ValueError("s_cons contains NaN or Inf")
    if not bool(((s_cons >= 0) & (s_cons <= 1)).all().item()):
        raise ValueError("s_cons must be in [0,1]")

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(y_llm.detach().cpu(), output_dir / "y_llm.pt")
    torch.save(c_llm.detach().cpu(), output_dir / "c_llm.pt")
    torch.save(s_cons.detach().cpu(), output_dir / "s_cons.pt")
    torch.save(query_mask.detach().cpu(), output_dir / "query_mask.pt")
    write_jsonl(output_dir / "llm_records.jsonl", records)
    save_json(output_dir / "command_log.json", command_log(args, device, created_at))

    if is_partial:
        with open(output_dir / "PARTIAL_RUN_DO_NOT_USE_FOR_FUSION.txt", "w", encoding="utf-8") as fp:
            fp.write("This Stage2A run processed only the first " + str(process_samples) + " samples.\n")
            fp.write("safe_for_fusion=false. Use a full run for fusion experiments.\n")

    summary = {
        "stage": "stage2a_llm_semantic_path",
        "dataset": args.dataset,
        "missing_rate": args.missing_rate,
        "missing_rate_percent": missing_rate_percent(args.missing_rate),
        "seed": args.seed,
        "stage1_dir": str(stage1_dir),
        "output_dir": str(output_dir),
        "provider": args.provider,
        "embedding_provider": args.embedding_provider,
        "embedding_dim": int(embedding_dim),
        "tensor_shapes": {
            "y_llm": shape_list(y_llm),
            "c_llm": shape_list(c_llm),
            "s_cons": shape_list(s_cons),
            "query_mask": shape_list(query_mask),
            "y_stat": shape_list(y_stat),
            "latent_fea": shape_list(latent_fea),
            "available_mask": shape_list(available_mask),
            "inc_mask": shape_list(inc_mask),
            "labels": shape_list(labels),
        },
        "mask_semantics": "1=observed, 0=missing",
        "query_mask_semantics": "1=missing view requiring or receiving LLM semantic recovery, 0=observed view",
        "observed_y_llm_policy": "observed views are copied from latent_fea; query_mask distinguishes them from LLM recovered positions",
        "observed_c_llm_policy": "observed views are assigned c_llm=0.0 because no LLM query is needed",
        "observed_s_cons_policy": "observed views are assigned s_cons=1.0",
        "missing_unprocessed_policy": "partial runs fill unprocessed missing y_llm with y_stat fallback and c_llm=0.0",
        "is_partial": bool(is_partial),
        "max_samples": args.max_samples,
        "safe_for_fusion": not is_partial,
        "num_processed_samples": int(process_samples),
        "num_total_samples": int(num_samples),
        "num_total_queries": int(total_query_targets),
        "num_processed_queries": int(processed_queries),
        "num_skipped_queries": int(total_query_targets - processed_queries),
        "device_requested": args.device,
        "device_used": str(device),
        "created_at": created_at,
        "stage1_safe_for_stage2a": bool(stage1_summary.get("safe_for_stage2a", False)),
    }
    save_json(output_dir / "run_summary.json", summary)

    print("Stage2A LLM semantic path exported to " + str(output_dir))
    print("y_llm shape: " + str(summary["tensor_shapes"]["y_llm"]))
    print("query_mask shape: " + str(summary["tensor_shapes"]["query_mask"]))
    print("processed queries: " + str(processed_queries) + " / " + str(total_query_targets))
    if is_partial:
        print("Partial run: safe_for_fusion=false")


if __name__ == "__main__":
    main()
