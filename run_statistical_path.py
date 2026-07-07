import argparse
import copy
import json
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import evaluation
from configure import get_default_config
from datasets import get_loader
from loss import TransformerLoss
from model import get_model
from util import compute_knn_graphs, set_seed


ACTUAL_TRAINING_MODE = "embedding_pretrained_then_frozen_train_ETrans_only"
TRAINING_MODE = "stage1_embedding_pretrain_frozen_encoder_transformer_generator"


def parse_args():
    parser = argparse.ArgumentParser(description="Export LLM-GIMVC Stage 1 statistical path artifacts.")
    parser.add_argument("--dataset", type=str, default="BDGP")
    parser.add_argument("--missing-rate", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--output-root", type=str, default="outputs/statistical_path")
    parser.add_argument("--loss-target", choices=["visible", "heldout"], default="heldout")
    parser.add_argument("--epochs", type=int, default=None, help="Override Transformer training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override loader and Transformer batch size.")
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


def tensor_shape(value):
    return list(value.shape)


def json_ready(value):
    if isinstance(value, dict):
        return {k: json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def finite_or_raise(name, tensor):
    if not torch.isfinite(tensor).all().item():
        raise ValueError(name + " contains NaN or Inf values; refusing to save Stage 1 artifacts.")


def cpu_state_dict(module):
    return {key: value.detach().cpu() for key, value in module.state_dict().items()}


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


def get_command():
    return subprocess.list2cmdline([sys.executable] + sys.argv)


def build_command_log(args, device, output_dir, created_at):
    cuda_available = torch.cuda.is_available()
    cuda_device_count = torch.cuda.device_count() if cuda_available else 0
    cuda_devices = []
    if cuda_available:
        for idx in range(cuda_device_count):
            cuda_devices.append(torch.cuda.get_device_name(idx))

    return {
        "command": get_command(),
        "argv": sys.argv,
        "parsed_args": vars(args),
        "created_at": created_at,
        "output_dir": str(output_dir),
        "git_commit": get_git_commit(Path(__file__).resolve().parent),
        "python": {
            "version": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
        },
        "torch": {
            "version": torch.__version__,
            "cuda_available": cuda_available,
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "device_requested": args.device,
            "device_used": str(device),
            "cuda_device_count": cuda_device_count,
            "cuda_devices": cuda_devices,
        },
    }


def configure(args):
    cfg = get_default_config(args.dataset)
    cfg["Dataset"]["name"] = args.dataset
    cfg["Dataset"]["missing_rate"] = args.missing_rate
    cfg["training"]["seed"] = args.seed
    cfg["print_num"] = 10

    if args.epochs is not None:
        cfg["training"]["epoch_tf"] = args.epochs
    if args.batch_size is not None:
        cfg["Dataset"]["batch_size"] = args.batch_size
        cfg["training"]["batch_size_tf"] = args.batch_size

    return cfg


def build_model(cfg, device):
    return get_model(
        cfg["Module"]["in_dim"],
        d_model=cfg["Module"]["trans_dim"],
        n_layers=cfg["Module"]["trans_layers"],
        heads=cfg["Module"]["trans_headers"],
        classes_num=cfg["Dataset"]["num_classes"],
        dropout=cfg["Module"]["trans_dropout"],
        device=device,
    )


def weighted_mse(loss_model, prediction, target, weight):
    denom = weight.float().sum() * target.shape[-1]
    if denom.item() == 0:
        return None
    return loss_model.weighted_wmse_loss(prediction, target, weight, reduction="sum") / denom


def train_embedding(module, loader, masked_x, inc_idx, cfg, device):
    epochs = cfg["training"]["epoch_em"]
    start_graph = cfg["training"]["start_graph"]
    lambda_graph = cfg["training"]["lambda_graph"]
    num_views = cfg["Dataset"]["num_views"]

    loss_model = TransformerLoss()
    optimizer = torch.optim.Adam(
        list(module.embedding_layers.parameters()) + list(module.re_embedding_layers.parameters()),
        lr=cfg["training"]["lr"],
    )

    all_graph = torch.tensor(
        compute_knn_graphs(masked_x, inc_idx, k=cfg["Dataset"]["knn"]),
        device=device,
        dtype=torch.float32,
    )
    z_all = torch.ones(
        (num_views, cfg["Dataset"]["num_sample"], cfg["Module"]["trans_dim"]),
        device=device,
    )

    module.train()
    for epoch in range(epochs):
        for x_list, inc, idx in loader:
            x_bar, z = module.forward_embedding(copy.deepcopy(x_list))
            mse_loss = loss_model.weighted_wmse_loss(x_bar, x_list, inc)
            graph_loss = 0
            if epoch > start_graph:
                graph_loss = loss_model.graph_loss(all_graph[:, idx], z, z_all)
            loss = mse_loss + graph_loss * lambda_graph

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            for view_idx in range(num_views):
                z_all[view_idx][idx] = z[view_idx].detach().clone()


def encode_available_latents(module, features, inc_idx, device):
    all_x = [torch.from_numpy(x).to(device) for x in features]
    available_mask = torch.from_numpy(inc_idx).to(device)

    module.eval()
    with torch.no_grad():
        _, z_list = module.forward_embedding(copy.deepcopy(all_x))
        latent_fea = torch.stack(z_list, dim=1)
        latent_fea = latent_fea * available_mask.unsqueeze(-1).expand_as(latent_fea).float()

    return latent_fea.detach(), available_mask.detach()


def freeze_embedding_layers(module):
    for param in module.embedding_layers.parameters():
        param.requires_grad = False
    for param in module.re_embedding_layers.parameters():
        param.requires_grad = False
    for param in module.DTrans.parameters():
        param.requires_grad = False


def sample_masks(out_mask, loss_target):
    in_mask = torch.zeros_like(out_mask)
    target_mask = torch.zeros_like(out_mask)
    visible_fallback_rows = 0

    for row_idx in range(out_mask.shape[0]):
        visible = torch.nonzero(out_mask[row_idx] > 0, as_tuple=False).flatten()
        visible_count = visible.numel()
        if visible_count == 0:
            continue

        if loss_target == "heldout" and visible_count > 1:
            order = visible[torch.randperm(visible_count, device=out_mask.device)]
            input_count = int(torch.randint(1, visible_count, (1,), device=out_mask.device).item())
            input_views = order[:input_count]
            target_views = order[input_count:]
            in_mask[row_idx, input_views] = 1
            target_mask[row_idx, target_views] = 1
        elif loss_target == "heldout":
            in_mask[row_idx, visible] = 1
            target_mask[row_idx, visible] = 1
            visible_fallback_rows += 1
        else:
            random_bits = torch.randint(0, 2, (visible_count,), device=out_mask.device)
            if int(random_bits.sum().item()) == 0:
                random_bits[torch.randint(0, visible_count, (1,), device=out_mask.device)] = 1
            in_mask[row_idx, visible] = random_bits.to(out_mask.dtype)
            if loss_target == "visible":
                target_mask[row_idx, visible] = 1

    return in_mask, target_mask, visible_fallback_rows


def train_transformer(module, latent_fea, available_mask, cfg, args):
    freeze_embedding_layers(module)
    loss_model = TransformerLoss()
    optimizer = torch.optim.Adam(module.ETrans.parameters(), lr=cfg["training"]["lr"])

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    dataset = TensorDataset(latent_fea.detach(), available_mask.detach(), torch.arange(latent_fea.shape[0], device=latent_fea.device))
    loader = DataLoader(
        dataset,
        batch_size=cfg["training"]["batch_size_tf"],
        shuffle=True,
        generator=generator,
    )

    stats = {
        "batches": 0,
        "optimizer_steps": 0,
        "skipped_zero_target_batches": 0,
        "last_epoch_loss": None,
        "visible_fallback_batches": 0,
        "visible_fallback_rows": 0,
        "requested_loss_target": args.loss_target,
        "actual_loss_target": args.loss_target,
    }

    module.train()
    for _ in range(cfg["training"]["epoch_tf"]):
        epoch_loss_sum = 0.0
        epoch_steps = 0

        for fea, out_mask, _ in loader:
            in_mask, target_mask, visible_fallback_rows = sample_masks(out_mask, args.loss_target)
            if visible_fallback_rows > 0:
                stats["visible_fallback_rows"] += visible_fallback_rows
                stats["visible_fallback_batches"] += 1
                stats["actual_loss_target"] = args.loss_target + "_with_visible_fallback"
            mask_fea = fea * in_mask.unsqueeze(-1).expand_as(fea).float()
            prediction = module.forward_transformer(mask_fea, in_mask)
            loss = weighted_mse(loss_model, prediction, fea, target_mask)
            stats["batches"] += 1

            if loss is None:
                stats["skipped_zero_target_batches"] += 1
                continue

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            stats["optimizer_steps"] += 1
            epoch_steps += 1
            epoch_loss_sum += float(loss.detach().cpu().item())

        if epoch_steps > 0:
            stats["last_epoch_loss"] = epoch_loss_sum / epoch_steps

    return stats


def export_artifacts(module, latent_fea, available_mask, labels, cfg, args, output_dir, train_stats, elapsed_seconds):
    created_at = datetime.now().astimezone().isoformat()
    module.eval()
    with torch.no_grad():
        y_stat = module.forward_transformer(latent_fea, available_mask)

    latent_cpu = latent_fea.detach().cpu()
    available_mask_cpu = available_mask.detach().cpu()
    inc_mask_cpu = available_mask_cpu.clone()
    y_stat_cpu = y_stat.detach().cpu()
    labels_cpu = torch.from_numpy(labels).detach().cpu()

    finite_or_raise("latent_fea", latent_cpu)
    finite_or_raise("y_stat", y_stat_cpu)

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(y_stat_cpu, output_dir / "y_stat.pt")
    torch.save(latent_cpu, output_dir / "latent_fea.pt")
    torch.save(available_mask_cpu, output_dir / "available_mask.pt")
    torch.save(inc_mask_cpu, output_dir / "inc_mask.pt")
    torch.save(labels_cpu, output_dir / "labels.pt")
    torch.save(
        {
            "model": cpu_state_dict(module),
            "view_encoders": cpu_state_dict(module.embedding_layers),
            "view_decoders": cpu_state_dict(module.re_embedding_layers),
            "transformer_generator": cpu_state_dict(module.ETrans),
            "config": cfg,
            "training_mode": TRAINING_MODE,
            "actual_training_mode": ACTUAL_TRAINING_MODE,
        },
        output_dir / "model.pt",
    )

    clustering_metrics = None
    try:
        emb = y_stat_cpu.mean(dim=1).numpy()
        clustering_metrics = evaluation.clustering([emb], labels)["kmeans"]
    except Exception as exc:
        clustering_metrics = {"error": repr(exc)}

    command_log = build_command_log(args, latent_fea.device, output_dir, created_at)
    with open(output_dir / "command_log.json", "w", encoding="utf-8") as fp:
        json.dump(json_ready(command_log), fp, indent=2)

    summary = {
        "stage": "stage1_statistical_path",
        "dataset": args.dataset,
        "missing_rate": args.missing_rate,
        "missing_rate_percent": missing_rate_percent(args.missing_rate),
        "seed": args.seed,
        "device": str(latent_fea.device),
        "output_dir": str(output_dir),
        "num_samples": int(latent_cpu.shape[0]),
        "num_views": int(latent_cpu.shape[1]),
        "latent_dim": int(latent_cpu.shape[2]),
        "y_stat_shape": tensor_shape(y_stat_cpu),
        "latent_fea_shape": tensor_shape(latent_cpu),
        "available_mask_shape": tensor_shape(available_mask_cpu),
        "inc_mask_shape": tensor_shape(inc_mask_cpu),
        "labels_shape": tensor_shape(labels_cpu),
        "loss_target": args.loss_target,
        "actual_loss_target": train_stats.get("actual_loss_target", args.loss_target),
        "training_mode": TRAINING_MODE,
        "actual_training_mode": ACTUAL_TRAINING_MODE,
        "safe_for_stage2a": True,
        "command": command_log["command"],
        "created_at": created_at,
        "device_requested": args.device,
        "device_used": str(latent_fea.device),
        "labels_used_for_training": False,
        "labels_used_for_final_evaluation": True,
        "embedding_epochs": cfg["training"]["epoch_em"],
        "transformer_epochs": cfg["training"]["epoch_tf"],
        "batch_size": {
            "embedding": cfg["Dataset"]["batch_size"],
            "transformer": cfg["training"]["batch_size_tf"],
        },
        "learning_rate": cfg["training"]["lr"],
        "tensor_shapes": {
            "latent_fea": tensor_shape(latent_cpu),
            "available_mask": tensor_shape(available_mask_cpu),
            "inc_mask": tensor_shape(inc_mask_cpu),
            "y_stat": tensor_shape(y_stat_cpu),
            "labels": tensor_shape(labels_cpu),
        },
        "available_mask_semantics": "1 means view exists, 0 means view is missing",
        "inc_mask_semantics": "same_as_available_mask; 1 means view exists, 0 means view is missing",
        "mask_summary": {
            "visible_per_view": available_mask_cpu.sum(dim=0).tolist(),
            "all_missing_rows": int((available_mask_cpu.sum(dim=1) == 0).sum().item()),
        },
        "train_stats": train_stats,
        "clustering_metrics_on_y_stat_mean": clustering_metrics,
        "elapsed_seconds": elapsed_seconds,
        "config": json_ready(cfg),
        "artifacts": {
            "y_stat": "y_stat.pt",
            "latent_fea": "latent_fea.pt",
            "available_mask": "available_mask.pt",
            "inc_mask": "inc_mask.pt",
            "labels": "labels.pt",
            "model": "model.pt",
            "run_summary": "run_summary.json",
            "command_log": "command_log.json",
        },
    }

    with open(output_dir / "run_summary.json", "w", encoding="utf-8") as fp:
        json.dump(json_ready(summary), fp, indent=2)

    return summary


def main():
    args = parse_args()
    cfg = configure(args)
    device = resolve_device(args.device)
    output_dir = Path(args.output_root) / args.dataset / missing_dir_name(args.missing_rate) / ("seed_" + str(args.seed))

    set_seed(args.seed)
    started_at = time.time()

    loader, features, labels, inc_idx, masked_x = get_loader(cfg, device)
    module = build_model(cfg, device)

    train_embedding(module, loader, masked_x, inc_idx, cfg, device)
    latent_fea, available_mask = encode_available_latents(module, features, inc_idx, device)
    train_stats = train_transformer(module, latent_fea, available_mask, cfg, args)

    elapsed_seconds = time.time() - started_at
    summary = export_artifacts(
        module,
        latent_fea,
        available_mask,
        labels,
        cfg,
        args,
        output_dir,
        train_stats,
        elapsed_seconds,
    )

    print("Stage 1 statistical path exported to " + str(output_dir))
    print("latent_fea shape: " + str(summary["tensor_shapes"]["latent_fea"]))
    print("y_stat shape: " + str(summary["tensor_shapes"]["y_stat"]))


if __name__ == "__main__":
    main()
