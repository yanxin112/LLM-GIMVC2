import argparse
import json
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Stage 1 statistical-only recovered representations.")
    parser.add_argument("--stage1-dir", required=True, help="Directory containing Stage 1 statistical path outputs.")
    parser.add_argument("--dataset", type=str, default="BDGP")
    parser.add_argument("--missing-rate", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--representation", choices=["mean"], default="mean")
    parser.add_argument("--output-root", type=str, default="results/stage1_statistical_only")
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


def load_tensor(path):
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        value = torch.load(path, map_location="cpu")
    if not torch.is_tensor(value):
        raise TypeError(str(path) + " did not contain a torch.Tensor")
    return value


def required_tensor(stage1_dir, filename):
    path = stage1_dir / filename
    if not path.is_file():
        raise FileNotFoundError("Missing required Stage 1 tensor: " + str(path))
    return load_tensor(path)


def l2_normalize(x, eps=1e-12):
    norms = np.linalg.norm(x, ord=2, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return x / norms


def remap_labels(labels):
    unique = np.unique(labels)
    mapping = {label: idx for idx, label in enumerate(unique)}
    return np.array([mapping[label] for label in labels], dtype=np.int64), unique


def clustering_accuracy(y_true, y_pred):
    y_true_mapped, true_classes = remap_labels(y_true)
    pred_classes = np.unique(y_pred)
    true_count = len(true_classes)
    pred_count = len(pred_classes)
    size = max(true_count, pred_count)

    pred_mapping = {label: idx for idx, label in enumerate(pred_classes)}
    y_pred_mapped = np.array([pred_mapping[label] for label in y_pred], dtype=np.int64)

    weights = np.zeros((size, size), dtype=np.int64)
    for pred, true in zip(y_pred_mapped, y_true_mapped):
        weights[pred, true] += 1

    try:
        from scipy.optimize import linear_sum_assignment

        row_ind, col_ind = linear_sum_assignment(weights.max() - weights)
        matched = weights[row_ind, col_ind].sum()
    except Exception:
        from munkres import Munkres

        cost = weights.max() - weights
        matched = sum(weights[row, col] for row, col in Munkres().compute(cost.tolist()))

    return float(matched) / float(len(y_true))


def purity_score(y_true, y_pred):
    matrix = contingency_matrix(y_true, y_pred)
    return float(np.sum(np.max(matrix, axis=0))) / float(np.sum(matrix))


def compute_metrics(embedding, labels, seed):
    labels = labels.astype(np.int64)
    n_clusters = int(np.unique(labels).shape[0])
    if n_clusters < 2:
        raise ValueError("KMeans requires at least 2 clusters, got " + str(n_clusters))

    kmeans = KMeans(n_clusters=n_clusters, n_init=10, max_iter=300, random_state=seed)
    pred = kmeans.fit_predict(embedding)

    return {
        "ACC": clustering_accuracy(labels, pred),
        "NMI": float(normalized_mutual_info_score(labels, pred)),
        "ARI": float(adjusted_rand_score(labels, pred)),
        "Purity": purity_score(labels, pred),
    }, pred, n_clusters


def build_recovered(latent_fea, y_stat, available_mask):
    if latent_fea.ndim != 3:
        raise ValueError("latent_fea must have shape [N, V, D], got " + str(list(latent_fea.shape)))
    if y_stat.ndim != 3:
        raise ValueError("y_stat must have shape [N, V, D], got " + str(list(y_stat.shape)))
    if available_mask.ndim != 2:
        raise ValueError("available_mask must have shape [N, V], got " + str(list(available_mask.shape)))
    if latent_fea.shape != y_stat.shape:
        raise ValueError("latent_fea and y_stat shapes differ: " + str(list(latent_fea.shape)) + " vs " + str(list(y_stat.shape)))
    if latent_fea.shape[:2] != available_mask.shape:
        raise ValueError("available_mask shape does not match latent tensors: " + str(list(available_mask.shape)) + " vs " + str(list(latent_fea.shape)))
    if not torch.isfinite(latent_fea).all().item():
        raise ValueError("latent_fea contains NaN or Inf")
    if not torch.isfinite(y_stat).all().item():
        raise ValueError("y_stat contains NaN or Inf")

    mask = available_mask.float().unsqueeze(-1)
    return mask * latent_fea + (1.0 - mask) * y_stat


def aggregate_representation(recovered, representation):
    if representation != "mean":
        raise ValueError("Unsupported representation: " + representation)
    embedding = recovered.mean(dim=1).numpy()
    return l2_normalize(embedding)


def output_dir_for(args):
    return Path(args.output_root) / args.dataset / missing_dir_name(args.missing_rate) / ("seed_" + str(args.seed))


def save_json(path, value):
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(value, fp, indent=2)


def save_markdown(path, summary, metrics, error):
    lines = [
        "# Stage 1 Statistical-Only Evaluation",
        "",
        "- Dataset: `" + str(summary["dataset"]) + "`",
        "- Stage 1 dir: `" + str(summary["stage1_dir"]) + "`",
        "- Representation: `" + str(summary["representation"]) + "`",
        "- Passed: `" + str(summary["passed"]) + "`",
        "",
    ]

    if metrics:
        lines.extend([
            "## Metrics",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
        ])
        for key in ["ACC", "NMI", "ARI", "Purity"]:
            lines.append("| `" + key + "` | " + ("%.6f" % metrics[key]) + " |")

    if error:
        lines.extend(["", "## Error", "", "```text", error["message"], "", error["traceback"], "```"])

    lines.extend([
        "",
        "## Shapes",
        "",
        "- `latent_fea`: `" + str(summary.get("latent_fea_shape")) + "`",
        "- `y_stat`: `" + str(summary.get("y_stat_shape")) + "`",
        "- `available_mask`: `" + str(summary.get("available_mask_shape")) + "`",
        "- `labels`: `" + str(summary.get("labels_shape")) + "`",
        "- `recovered`: `" + str(summary.get("recovered_shape")) + "`",
        "- `embedding`: `" + str(summary.get("embedding_shape")) + "`",
    ])

    with open(path, "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")


def run_evaluation(args):
    stage1_dir = Path(args.stage1_dir)
    output_dir = output_dir_for(args)
    output_dir.mkdir(parents=True, exist_ok=True)

    created_at = datetime.now().astimezone().isoformat()
    summary = {
        "stage": "stage1_statistical_only_baseline",
        "dataset": args.dataset,
        "missing_rate": args.missing_rate,
        "missing_rate_percent": missing_rate_percent(args.missing_rate),
        "seed": args.seed,
        "representation": args.representation,
        "stage1_dir": str(stage1_dir),
        "output_dir": str(output_dir),
        "created_at": created_at,
        "labels_used_for_training": False,
        "labels_used_for_cluster_count_and_metrics": True,
        "passed": False,
    }

    metrics = None
    error = None

    try:
        latent_fea = required_tensor(stage1_dir, "latent_fea.pt")
        y_stat = required_tensor(stage1_dir, "y_stat.pt")
        available_mask = required_tensor(stage1_dir, "available_mask.pt")
        labels = required_tensor(stage1_dir, "labels.pt")

        recovered = build_recovered(latent_fea, y_stat, available_mask)
        embedding = aggregate_representation(recovered, args.representation)
        labels_np = labels.detach().cpu().numpy()

        metrics, pred, n_clusters = compute_metrics(embedding, labels_np, args.seed)
        summary.update({
            "passed": True,
            "num_samples": int(latent_fea.shape[0]),
            "num_views": int(latent_fea.shape[1]),
            "latent_dim": int(latent_fea.shape[2]),
            "num_clusters": int(n_clusters),
            "latent_fea_shape": list(latent_fea.shape),
            "y_stat_shape": list(y_stat.shape),
            "available_mask_shape": list(available_mask.shape),
            "labels_shape": list(labels.shape),
            "recovered_shape": list(recovered.shape),
            "embedding_shape": list(embedding.shape),
            "metrics": metrics,
        })
        save_json(output_dir / "metrics.json", metrics)
        save_json(output_dir / "cluster_assignments.json", {"y_pred": pred.tolist()})
    except Exception as exc:
        error = {
            "message": repr(exc),
            "traceback": traceback.format_exc(),
        }
        summary["error"] = error
        save_json(output_dir / "metrics.json", {"error": error["message"]})

    save_json(output_dir / "eval_summary.json", summary)
    save_markdown(output_dir / "eval_report.md", summary, metrics, error)

    return summary, metrics, error, output_dir


def main():
    args = parse_args()
    summary, metrics, error, output_dir = run_evaluation(args)

    print("Stage 1 statistical-only evaluation: " + ("PASS" if summary["passed"] else "FAIL"))
    print("Output dir: " + str(output_dir))
    if metrics:
        for key in ["ACC", "NMI", "ARI", "Purity"]:
            print(key + ": " + ("%.6f" % metrics[key]))
    if error:
        print("Error: " + error["message"])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
