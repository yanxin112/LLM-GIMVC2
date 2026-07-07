import json
from pathlib import Path

import numpy as np
import torch


def load_tensor(path):
    """Load a torch tensor on CPU and reject tensors containing NaN or Inf."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("Tensor file does not exist: " + str(path))

    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        value = torch.load(path, map_location="cpu")

    if not torch.is_tensor(value):
        raise TypeError(str(path) + " did not contain a torch.Tensor")

    _finite_or_raise(path.name, value)
    return value


def l2_normalize(x, eps=1e-12):
    """L2-normalize a [N,D] tensor or ndarray without dividing by zero."""
    if torch.is_tensor(x):
        if x.ndim != 2:
            raise ValueError("l2_normalize expects [N,D], got " + str(list(x.shape)))
        x_float = x.float()
        norms = torch.linalg.norm(x_float, ord=2, dim=1, keepdim=True).clamp_min(eps)
        return x_float / norms

    array = np.asarray(x, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError("l2_normalize expects [N,D], got " + str(list(array.shape)))
    norms = np.linalg.norm(array, ord=2, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return array / norms


def build_representation(tensor, representation, mask=None):
    """Build mean/sum/concat representation from a [N,V,D] tensor."""
    if not torch.is_tensor(tensor):
        raise TypeError("tensor must be a torch.Tensor")
    if tensor.ndim != 3:
        raise ValueError("tensor must have shape [N,V,D], got " + str(list(tensor.shape)))
    _finite_or_raise("tensor", tensor)

    if representation not in {"mean", "sum", "concat"}:
        raise ValueError("Unsupported representation: " + str(representation))

    mask_float = None
    if mask is not None:
        if not torch.is_tensor(mask):
            raise TypeError("mask must be a torch.Tensor when provided")
        if mask.ndim != 2 or mask.shape != tensor.shape[:2]:
            raise ValueError(
                "mask must have shape [N,V] matching tensor, got "
                + str(list(mask.shape))
                + " vs "
                + str(list(tensor.shape))
            )
        if not _is_binary_tensor(mask):
            raise ValueError("mask must contain only 0/1 or bool values")
        mask_float = mask.to(tensor.device).float()

    tensor_float = tensor.float()
    if representation == "mean":
        if mask_float is None:
            return tensor_float.mean(dim=1)
        counts = mask_float.sum(dim=1, keepdim=True)
        if bool((counts <= 0).any().item()):
            raise ValueError("mask-aware mean requires at least one selected view per sample")
        return (tensor_float * mask_float.unsqueeze(-1)).sum(dim=1) / counts

    if representation == "sum":
        if mask_float is None:
            return tensor_float.sum(dim=1)
        return (tensor_float * mask_float.unsqueeze(-1)).sum(dim=1)

    # concat
    if mask_float is not None:
        tensor_float = tensor_float * mask_float.unsqueeze(-1)
    return tensor_float.reshape(tensor_float.shape[0], tensor_float.shape[1] * tensor_float.shape[2])


def run_kmeans_eval(rep, labels, num_classes, seed, return_pred=False):
    """Run L2-normalized KMeans and return ACC/NMI/ARI/Purity."""
    try:
        from sklearn.cluster import KMeans
    except Exception as exc:
        raise ImportError("scikit-learn is required for run_kmeans_eval: " + repr(exc))

    rep_np = _to_numpy_2d(rep, "rep")
    labels_np = _to_numpy_1d(labels, "labels")

    if rep_np.shape[0] != labels_np.shape[0]:
        raise ValueError(
            "rep and labels must have the same N, got "
            + str(rep_np.shape[0])
            + " vs "
            + str(labels_np.shape[0])
        )

    if num_classes is None:
        num_classes = infer_num_classes(labels_np)
    if int(num_classes) < 2:
        raise ValueError("KMeans requires at least 2 classes, got " + str(num_classes))
    if infer_num_classes(labels_np) != int(num_classes):
        raise ValueError(
            "num_classes does not match labels unique count: "
            + str(num_classes)
            + " vs "
            + str(infer_num_classes(labels_np))
        )

    rep_norm = l2_normalize(rep_np)
    if not np.isfinite(rep_norm).all():
        raise ValueError("Normalized representation contains NaN or Inf")

    kmeans = KMeans(n_clusters=int(num_classes), n_init=10, max_iter=300, random_state=int(seed))
    y_pred = kmeans.fit_predict(rep_norm)

    labels_mapped, _ = _remap_labels(labels_np)
    metrics_from_project = _project_metrics(labels_mapped, y_pred, int(num_classes))
    if metrics_from_project is not None:
        if return_pred:
            return metrics_from_project, y_pred
        return metrics_from_project

    metrics = {
        "ACC": _clustering_accuracy(labels_mapped, y_pred),
        "NMI": _normalized_mutual_info_score(labels_mapped, y_pred),
        "ARI": _adjusted_rand_score(labels_mapped, y_pred),
        "Purity": _purity_score(labels_mapped, y_pred),
    }
    if return_pred:
        return metrics, y_pred
    return metrics


def infer_num_classes(labels):
    labels_np = _to_numpy_1d(labels, "labels")
    return int(np.unique(labels_np).shape[0])


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(_json_ready(obj), fp, indent=2)


def _finite_or_raise(name, tensor):
    if torch.is_floating_point(tensor) or torch.is_complex(tensor):
        if not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(str(name) + " contains NaN or Inf")


def _is_binary_tensor(tensor):
    if tensor.dtype == torch.bool:
        return True
    unique_values = torch.unique(tensor.detach().cpu())
    return all(value.item() in (0, 1) for value in unique_values)


def _to_numpy_2d(value, name):
    if torch.is_tensor(value):
        array = value.detach().cpu().numpy()
    else:
        array = np.asarray(value)
    if array.ndim != 2:
        raise ValueError(name + " must have shape [N,D], got " + str(list(array.shape)))
    if not np.isfinite(array).all():
        raise ValueError(name + " contains NaN or Inf")
    return array.astype(np.float32, copy=False)


def _to_numpy_1d(value, name):
    if torch.is_tensor(value):
        array = value.detach().cpu().numpy()
    else:
        array = np.asarray(value)
    if array.ndim != 1:
        raise ValueError(name + " must have shape [N], got " + str(list(array.shape)))
    return array


def _remap_labels(labels):
    unique = np.unique(labels)
    mapping = {label: idx for idx, label in enumerate(unique)}
    mapped = np.array([mapping[label] for label in labels], dtype=np.int64)
    return mapped, unique


def _project_metrics(y_true, y_pred, num_classes):
    try:
        import evaluation

        scores, _ = evaluation.clustering_metric(y_true, y_pred, num_classes)
        return {
            "ACC": float(scores["accuracy"]),
            "NMI": float(scores["NMI"]),
            "ARI": float(scores["ARI"]),
            "Purity": float(scores["PUR"]),
        }
    except Exception:
        return None


def _clustering_accuracy(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    true_classes = np.unique(y_true)
    pred_classes = np.unique(y_pred)
    size = max(len(true_classes), len(pred_classes))

    true_map = {label: idx for idx, label in enumerate(true_classes)}
    pred_map = {label: idx for idx, label in enumerate(pred_classes)}
    true_mapped = np.array([true_map[label] for label in y_true], dtype=np.int64)
    pred_mapped = np.array([pred_map[label] for label in y_pred], dtype=np.int64)

    weights = np.zeros((size, size), dtype=np.int64)
    for pred, true in zip(pred_mapped, true_mapped):
        weights[pred, true] += 1

    try:
        from scipy.optimize import linear_sum_assignment

        row_ind, col_ind = linear_sum_assignment(weights.max() - weights)
        matched = weights[row_ind, col_ind].sum()
    except Exception:
        from munkres import Munkres

        matched = sum(weights[row, col] for row, col in Munkres().compute((weights.max() - weights).tolist()))

    return float(matched) / float(len(y_true))


def _purity_score(y_true, y_pred):
    try:
        from sklearn.metrics.cluster import contingency_matrix
    except Exception as exc:
        raise ImportError("scikit-learn is required for Purity: " + repr(exc))

    matrix = contingency_matrix(y_true, y_pred)
    return float(np.sum(np.max(matrix, axis=0))) / float(np.sum(matrix))


def _normalized_mutual_info_score(y_true, y_pred):
    try:
        from sklearn.metrics import normalized_mutual_info_score
    except Exception as exc:
        raise ImportError("scikit-learn is required for NMI: " + repr(exc))
    return float(normalized_mutual_info_score(y_true, y_pred))


def _adjusted_rand_score(y_true, y_pred):
    try:
        from sklearn.metrics import adjusted_rand_score
    except Exception as exc:
        raise ImportError("scikit-learn is required for ARI: " + repr(exc))
    return float(adjusted_rand_score(y_true, y_pred))


def _json_ready(value):
    if isinstance(value, dict):
        return {key: _json_ready(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    return value
