from __future__ import annotations

import argparse
import logging
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Subset, random_split
from tqdm import tqdm

from src.datasets import DATASET_REGISTRY, get_dataset_entry
from src.datasets.imagenet_subsets import IMAGENET_SUBSETS
from src.inference import PathWeightedPredictor
from src.losses import (
    hierarchical_kl_loss,
    temperature_weighted_ce_loss,
)
from src.models import AdaptiveHierarchicalWeighter, HierCLIP, HierCLIPConfig, TreeAwareWeighter
from src.utils.data import build_dataset_transforms, dataset_defaults, resolve_dataset_name
from src.utils.logging import format_accuracy_dict, format_loss_dict
from hgclip.clip import clip

# [Added: hierarchical ImageNet subset support]
AVAILABLE_DATASETS = tuple(sorted(DATASET_REGISTRY.keys()))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HierCLIP training")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--device", type=str, default=None, help="Override device from config.")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        choices=AVAILABLE_DATASETS,
        help=(
            "Dataset override "
            "(cifar100, tieredimagenet, pets, food101, fgvc_aircraft, living17, entity30, nonliving26, entity13)."
        ),
    )
    return parser.parse_args()


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_alpha_loss(loss_cfg: Dict) -> float:
    """
    Resolve the temperature coefficient used for CE loss weighting.
    """
    value = loss_cfg.get("alpha_loss")
    if value is None:
        value = loss_cfg.get("ce_temperature_alpha")
    if value is None:
        value = loss_cfg.get("ce_alpha")
    if value is None:
        value = 3.0
    return float(value)


def _resolve_subset(dataset):
    if isinstance(dataset, Subset):
        base_dataset, parent_indices = _resolve_subset(dataset.dataset)
        current_indices = dataset.indices
        if hasattr(current_indices, "tolist"):
            current_indices = current_indices.tolist()
        else:
            current_indices = list(current_indices)
        if parent_indices is None:
            return base_dataset, current_indices
        resolved = [parent_indices[idx] for idx in current_indices]
        return base_dataset, resolved
    return dataset, None


def _compute_class_priors(dataset, hierarchy_spec, eps: float = 1.0e-8) -> List[torch.Tensor]:
    base_dataset, indices = _resolve_subset(dataset)
    level_ids = getattr(hierarchy_spec, "class_levels", []) or []
    level_nodes = getattr(hierarchy_spec, "level_node_ids", [])
    if level_ids and level_nodes:
        class_sizes = [int(level_nodes[lvl].numel()) for lvl in level_ids]
    elif getattr(hierarchy_spec, "class_names", None):
        class_sizes = [len(names) for names in hierarchy_spec.class_names]
    else:
        raise ValueError("Unable to infer class sizes for class prior computation")

    counts = [torch.zeros(size, dtype=torch.float64) for size in class_sizes]
    iterable = indices if indices is not None else range(len(base_dataset))
    for idx in iterable:
        sample = base_dataset[idx]
        labels = sample["labels"]
        for level_idx in range(min(len(class_sizes), labels.shape[-1])):
            label_idx = int(labels[level_idx])
            counts[level_idx][label_idx] += 1.0

    priors: List[torch.Tensor] = []
    for count in counts:
        prior = (count + eps) / (count.sum() + eps * count.numel())
        priors.append(prior.float())
    return priors


def build_dataloaders(cfg: Dict, dataset_name: str, clip_preprocess=None):
    dataset_cfg = cfg["dataset"]
    dataset_entry = get_dataset_entry(dataset_name)
    defaults = dataset_defaults(dataset_name)
    root = dataset_cfg.get("root") or defaults.get("root", "./data")
    download = dataset_cfg.get("download", False)
    batch_size = dataset_cfg.get("batch_size", 128)
    num_workers = dataset_cfg.get("num_workers", 4)
    val_split = dataset_cfg.get("val_split", defaults.get("val_split", 0.0))
    eval_split = str(dataset_cfg.get("eval_split", "")).lower()
    use_test_for_eval = eval_split == "test"
    pin_memory = bool(dataset_cfg.get("pin_memory", True))
    persistent_workers = bool(dataset_cfg.get("persistent_workers", num_workers > 0 and num_workers != 0))
    prefetch_factor = dataset_cfg.get("prefetch_factor")
    loader_kwargs: Dict[str, object] = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": persistent_workers if num_workers > 0 else False,
    }
    if num_workers > 0 and prefetch_factor is not None:
        loader_kwargs["prefetch_factor"] = int(prefetch_factor)

    preprocess_train, preprocess_eval = build_dataset_transforms(
        cfg,
        dataset_name,
        clip_preprocess,
    )

    dataset_cls = dataset_entry["dataset_cls"]
    dataset_kwargs = {
        "root": root,
        "split": "train",
        "transform": preprocess_train,
        "download": download,
        "hierarchy_spec": None,
    }
    domain = str(dataset_cfg.get("domain", defaults.get("domain", "source"))).lower()
    if dataset_name in IMAGENET_SUBSETS:
        # [Added: hierarchical ImageNet subset support]
        dataset_kwargs["domain"] = domain
    train_dataset = dataset_cls(**dataset_kwargs)
    hierarchy_spec = train_dataset.hierarchy_spec
    print(f"Dataset: {dataset_name} | Train samples: {len(train_dataset)}")
    sample = train_dataset[0]
    sample_image = sample["image"]
    sample_label = sample["labels"]
    print(
        "Sample image shape:",
        getattr(sample_image, "shape", "PIL"),
        "Label:",
        sample_label.tolist(),
    )

    val_dataset = None
    if dataset_name == "pets":
        # Pets uses TorchVision splits: trainval for training and test for evaluation.
        train_subset = train_dataset
        val_dataset = dataset_cls(
            root=root,
            split="test",
            transform=preprocess_eval,
            download=download,
            hierarchy_spec=None,
        )
        val_subset = None
    elif dataset_name == "fgvc_aircraft":
        train_subset = train_dataset
        val_dataset = dataset_cls(
            root=root,
            split="test",
            transform=preprocess_eval,
            download=download,
            hierarchy_spec=None,
        )
        val_subset = None
    elif dataset_name in IMAGENET_SUBSETS:
        if use_test_for_eval:
            val_dataset = dataset_cls(
                root=root,
                split="test",
                transform=preprocess_eval,
                download=download,
                hierarchy_spec=None,
                domain=domain,
            )
        else:
            val_dataset = dataset_cls(
                root=root,
                split="val",
                transform=preprocess_eval,
                download=download,
                hierarchy_spec=None,
                domain=domain,
            )
        train_subset = train_dataset
        val_subset = None
    elif use_test_for_eval:
        # Use the full training set for training and evaluate on the official test split.
        train_subset = train_dataset
        val_dataset = dataset_cls(
            root=root,
            split="test",
            transform=preprocess_eval,
            download=download,
            hierarchy_spec=None,
        )
        val_subset = None
    else:
        if val_split > 0:
            total = len(train_dataset)
            val_size = int(total * val_split)
            train_size = total - val_size
            train_subset, val_subset = random_split(
                train_dataset,
                [train_size, val_size],
                generator=torch.Generator().manual_seed(cfg.get("seed", 0)),
            )
        else:
            train_subset = train_dataset
            val_subset = None

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        **loader_kwargs,
    )

    val_loader = None
    if dataset_name in IMAGENET_SUBSETS and val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            **loader_kwargs,
        )
    elif val_dataset is not None:
        # e.g., pets uses TorchVision's predefined test split
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            **loader_kwargs,
        )
    elif val_subset is not None:
        # Reuse the same underlying dataset by slicing the training dataset; prefer eval transforms
        val_indices = val_subset.indices if isinstance(val_subset, Subset) else val_subset
        try:
            val_dataset = dataset_cls(
                root=root,
                split="train",
                transform=preprocess_eval,
                download=download,
                hierarchy_spec=getattr(train_dataset, "hierarchy_spec", None),
            )
            val_dataset = Subset(val_dataset, val_indices)
        except Exception:
            val_dataset = Subset(train_dataset, val_indices) if isinstance(val_indices, Sequence) else val_subset
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            **loader_kwargs,
        )

    return train_loader, val_loader, hierarchy_spec


def build_model(cfg: Dict, device: torch.device, hierarchy_spec, clip_model):
    clip_model = clip_model.to(device)
    clip_model.eval()
    for param in clip_model.parameters():
        param.requires_grad = False

    feature_dim = clip_model.text_projection.shape[1]
    agg_cfg = cfg["model"]["aggregator"]
    model_cfg = HierCLIPConfig(
        aggregator_in_dim=feature_dim,
        aggregator_hidden_dim=agg_cfg.get("hidden_dim", feature_dim),
        aggregator_out_dim=feature_dim,
        aggregator_layers=agg_cfg.get("layers", 2),
        aggregator_heads=agg_cfg.get("heads", 4),
        aggregator_dropout=agg_cfg.get("dropout", 0.1),
        aggregator_activation=agg_cfg.get("activation", "elu"),
    )

    model = HierCLIP(clip_model, hierarchy_spec, model_cfg).to(device)
    return model


def build_optimizer(cfg: Dict, model: HierCLIP):
    optim_cfg = cfg["optimizer"]
    lr = optim_cfg.get("lr", 5e-5)
    weight_decay = optim_cfg.get("weight_decay", 0.01)
    betas = tuple(optim_cfg.get("betas", (0.9, 0.98)))
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=betas)


def maybe_resume_from_checkpoint(
    cfg: Dict,
    model: HierCLIP,
    optimizer: torch.optim.Optimizer,
    weighter: AdaptiveHierarchicalWeighter,
    logger: logging.Logger,
) -> tuple[int, float]:
    training_cfg = cfg.get("training", {})
    resume_path = training_cfg.get("resume_from")
    if not resume_path:
        return 1, 0.0
    ckpt_path = Path(resume_path)
    if not ckpt_path.exists():
        warning = f"Resume checkpoint not found at {ckpt_path}; starting from scratch."
        print(warning)
        logger.warning(warning)
        return 1, 0.0
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    model_state = checkpoint.get("model_state", {})
    # --- [FIX] shape/class mismatch safety for head loading ---
    missing, unexpected = model.load_state_dict(model_state, strict=False)
    if missing or unexpected:
        warning = (
            f"Checkpoint loaded with missing={missing} unexpected={unexpected}. "
            "This usually happens when switching between CIFAR-100 and tieredImageNet; "
            "mismatched heads were skipped."
        )
        print(warning)
        logger.warning(warning)
    if "optimizer_state" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    if "adaptive_weight_state" in checkpoint:
        try:
            weighter.load_state_dict(checkpoint["adaptive_weight_state"])
        except RuntimeError:
            logger.warning("Adaptive weighter state was incompatible and has been reinitialized.")
    start_epoch = int(checkpoint.get("epoch", 0)) + 1
    best_path_acc = float(checkpoint.get("best_path_accuracy", 0.0))
    msg = f"Resumed from {ckpt_path} at epoch {start_epoch}."
    print(msg)
    logger.info(msg)
    return start_epoch, best_path_acc


def train_one_epoch(
    model: HierCLIP,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    loss_cfg: Dict,
    log_interval: int,
    epoch: int,
    weighter: AdaptiveHierarchicalWeighter,
    fine_to_coarse: torch.Tensor,
    tree_weighter: Optional[TreeAwareWeighter] = None,
) -> Dict[str, Dict[str, float] | List[float]]:
    model.train()
    lambda_hier = loss_cfg.get("lambda_hier", loss_cfg.get("lambda_tk", 0.25))
    lambda_hier = float(lambda_hier)
    mapping = fine_to_coarse.to(device=device, dtype=torch.long)
    progress_bar = tqdm(total=len(dataloader), desc=f"Epoch {epoch}", leave=False)

    weighter.begin_epoch(epoch)
    if tree_weighter is not None:
        tree_weighter.begin_epoch(epoch)

    alpha_loss = resolve_alpha_loss(loss_cfg)
    total_loss_accum = 0.0
    ce_accum = 0.0
    hier_accum = 0.0
    batch_count = 0
    layer_weight_accum = None
    last_layer_weights = None

    for batch in dataloader:
        images = batch["image"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(images)
        logits_per_level: List[torch.Tensor] = outputs["logits_per_level"]
        probs_per_level = [F.softmax(logits, dim=-1) for logits in logits_per_level]
        per_level_preds = [logits.argmax(dim=-1) for logits in logits_per_level]
        per_level_acc = []
        for level_idx, preds in enumerate(per_level_preds):
            level_labels = labels[:, level_idx]
            acc = (preds == level_labels).float().mean().detach()
            per_level_acc.append(acc)

        targets_per_level = [labels[:, level_idx] for level_idx in range(labels.size(1))]
        loss_ce, layer_weights = temperature_weighted_ce_loss(
            logits_per_level,
            targets_per_level,
            alpha_loss=alpha_loss,
        )
        if len(probs_per_level) < 2:
            raise ValueError("hierarchical_kl_loss requires at least coarse and fine levels.")
        coarse_probs = probs_per_level[0]
        fine_probs = probs_per_level[-1]
        loss_hier = hierarchical_kl_loss(coarse_probs, fine_probs, mapping)

        layer_weights_cpu = layer_weights.detach().cpu()
        if layer_weight_accum is None:
            layer_weight_accum = torch.zeros_like(layer_weights_cpu)
        layer_weight_accum += layer_weights_cpu
        last_layer_weights = layer_weights_cpu

        total_loss = loss_ce + lambda_hier * loss_hier

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        batch_size = images.size(0)
        total_loss_accum += float(total_loss.item())
        ce_accum += float(loss_ce.item())
        hier_accum += float(loss_hier.item())
        batch_count += 1

        weighter.accumulate(per_level_acc)
        if tree_weighter is not None:
            with torch.no_grad():
                ce_snapshot = [
                    F.cross_entropy(logits, target, reduction="mean")
                    for logits, target in zip(logits_per_level, targets_per_level)
                ]
            tree_weighter.accumulate(probs_per_level, ce_snapshot)

        progress_bar.update(1)
        progress_bar.set_postfix({"loss": f"{float(total_loss.item()):.4f}"})

    progress_bar.close()

    avg_losses = {}
    if batch_count > 0:
        avg_losses = {
            "loss_total": total_loss_accum / batch_count,
            "loss_ce": ce_accum / batch_count,
            "loss_hier": hier_accum / batch_count,
        }

    ce_weight_list: List[float] = []
    if layer_weight_accum is not None and batch_count > 0:
        ce_weight_list = (layer_weight_accum / batch_count).tolist()
    elif last_layer_weights is not None:
        ce_weight_list = last_layer_weights.tolist()

    weighter_state = weighter.end_epoch()
    tree_summary = tree_weighter.end_epoch() if tree_weighter is not None else None

    return {
        "losses": avg_losses,
        "epoch_weights": weighter_state.epoch_weights.cpu().tolist(),
        "avg_acc": weighter_state.avg_acc.cpu().tolist(),
        "acc_smooth": weighter_state.acc_smooth.cpu().tolist(),
        "next_weights": weighter_state.next_epoch_weights.cpu().tolist(),
        "ce_weights": ce_weight_list,
        "tree_summary": tree_summary,
    }


@torch.no_grad()
def evaluate(
    model: HierCLIP,
    dataloader: DataLoader,
    device: torch.device,
    predictor: PathWeightedPredictor,
    weighter: AdaptiveHierarchicalWeighter,
    tree_weighter: Optional[TreeAwareWeighter] = None,
) -> tuple[Dict[str, float], Dict[str, List[float]]]:
    model.eval()
    total_samples = 0
    per_level_correct = None
    path_correct = 0.0
    leaf_correct = 0.0

    progress_bar = tqdm(dataloader, desc="Evaluating", leave=False)
    base_weights = weighter.inference_weights(device)
    tree_weights = tree_weighter.inference_weights(device) if tree_weighter is not None else None
    if tree_weighter is not None and tree_weighter.use_for_inference:
        inference_weights = tree_weights
    else:
        inference_weights = base_weights

    for batch in progress_bar:
        images = batch["image"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(images)
        logits_per_level: List[torch.Tensor] = outputs["logits_per_level"]

        weights = inference_weights.unsqueeze(0).expand(images.size(0), -1)
        pred = predictor(logits_per_level, weights)
        per_level_top1 = pred["per_level_top1"]
        best_paths = pred["best_paths"].to(device)

        batch_size = labels.size(0)
        total_samples += batch_size
        if per_level_correct is None:
            per_level_correct = [0.0 for _ in per_level_top1]

        for idx, preds in enumerate(per_level_top1):
            per_level_correct[idx] += (preds.to(device) == labels[:, idx]).float().sum().item()

        leaf_correct += (per_level_top1[-1].to(device) == labels[:, -1]).float().sum().item()
        path_correct += (best_paths == labels).all(dim=1).float().sum().item()

    progress_bar.close()

    metrics = {}
    if total_samples > 0 and per_level_correct is not None:
        metrics.update(
            {f"level_{idx}_acc": correct / total_samples for idx, correct in enumerate(per_level_correct)}
        )
        metrics["leaf_accuracy"] = leaf_correct / total_samples
        metrics["path_accuracy"] = path_correct / total_samples

    stats = {
        "weights": inference_weights.cpu().tolist(),
        "acc_smooth": weighter.smoothed_accuracy().cpu().tolist(),
    }
    if tree_weights is not None:
        stats["tree_weights"] = tree_weights.cpu().tolist()
    return metrics, stats


def format_float_list(values: List[float]) -> str:
    if not values:
        return "[]"
    return "[" + ", ".join(f"{v:.4f}" for v in values) + "]"


def main():
    args = parse_args()
    cfg = load_config(args.config)

    seed = cfg.get("seed", 0)
    set_seed(seed)

    device_name = args.device or cfg.get("device", "cuda")
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataset_name = resolve_dataset_name(cfg, args.dataset)
    clip_model, preprocess = clip.load(cfg["model"]["clip_backbone"], device=device, jit=False)
    train_loader, val_loader, hierarchy_spec = build_dataloaders(
        cfg,
        dataset_name,
        preprocess,
    )
    fine_to_coarse = hierarchy_spec.leaf_to_parent
    model = build_model(cfg, device, hierarchy_spec, clip_model)
    optimizer = build_optimizer(cfg, model)

    log_dir = Path("log")
    log_dir.mkdir(parents=True, exist_ok=True)
    dataset_name = cfg.get("dataset", {}).get("name", "dataset")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"{dataset_name}_{timestamp}.log"

    logger = logging.getLogger("hierclip")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(file_handler)
    logger.propagate = False
    print(f"Logging training run to {log_path}")
    logger.info("Starting training run")

    loss_cfg = cfg.get("loss", {})
    aw_cfg = cfg.get("model", {}).get("adaptive_weight", {})
    warmup_epochs = aw_cfg.get("warmup_epochs", 5)

    weighter = AdaptiveHierarchicalWeighter(
        num_levels=len(model.class_levels),
        warmup_epochs=warmup_epochs,
        device=device,
    )
    weighter.to(device)
    alpha_loss_for_log = resolve_alpha_loss(loss_cfg)
    logger.info(
        "Adaptive weighting parameters: alpha_weight=%.3f, beta=%.3f, warmup_epochs=%d, levels=%d; alpha_loss=%.3f",
        weighter.alpha_weight,
        weighter.beta,
        warmup_epochs,
        len(model.class_levels),
        alpha_loss_for_log,
    )
    inference_cfg = cfg.get("inference", {})
    predictor = PathWeightedPredictor(
        paths=model.paths.to(device),
        beam_size=inference_cfg.get("beam_size"),
    )  # [MODIFIED FOR GLOBAL PATH LOG SCORING]

    training_cfg = cfg.get("training", {})
    epochs = training_cfg.get("epochs", 30)
    log_interval = training_cfg.get("log_interval", 50)
    eval_interval = training_cfg.get("eval_interval", 1)
    output_dir = Path(training_cfg.get("output_dir", "outputs"))
    output_dir.mkdir(parents=True, exist_ok=True)
    start_epoch, best_path_acc = maybe_resume_from_checkpoint(cfg, model, optimizer, weighter, logger)

    tree_cfg = cfg.get("model", {}).get("tree_weight", {}) if isinstance(cfg.get("model", {}), dict) else {}
    tree_weighter: Optional[TreeAwareWeighter] = None
    if tree_cfg.get("enable", False):
        class_priors = _compute_class_priors(train_loader.dataset, hierarchy_spec)
        tree_weighter = TreeAwareWeighter(hierarchy_spec.transitions, class_priors, tree_cfg).to(device)
        logger.info(
            "Tree-aware weighting enabled: alpha=%.3f beta=%.3f mu=%.3f nu=%.3f delta=%.3f zeta=%.3f (use_for_inference=%s)",
            tree_cfg.get("alpha", 1.0),
            tree_cfg.get("beta", 0.5),
            tree_cfg.get("mu", 1.0),
            tree_cfg.get("nu", 0.5),
            tree_cfg.get("delta", 0.1),
            tree_cfg.get("zeta", 0.1),
            str(tree_cfg.get("use_for_inference", False)),
        )

    for epoch in range(start_epoch, epochs + 1):
        train_summary = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            loss_cfg,
            log_interval,
            epoch,
            weighter,
            fine_to_coarse,
            tree_weighter,
        )
        # Temperature update driven by per-level accuracies
        model_cfg = cfg.get("model", {})
        try:
            avg_acc_tensor = torch.tensor(train_summary["avg_acc"], device=device, dtype=torch.float32)
            if hasattr(model, "similarity_head") and hasattr(model.similarity_head, "adjust_tau"):
                model.similarity_head.adjust_tau(avg_acc_tensor, epoch, model_cfg)
        except Exception:
            pass
        loss_text = format_loss_dict(train_summary["losses"])
        epoch_weight_text = format_float_list(train_summary["epoch_weights"])
        ce_weight_text = format_float_list(train_summary["ce_weights"])
        avg_acc_text = format_float_list(train_summary["avg_acc"])
        smooth_acc_text = format_float_list(train_summary["acc_smooth"])
        next_weight_text = format_float_list(train_summary["next_weights"])
        # Report current tau and fine/coarse ratio
        try:
            tau_text = format_float_list(model.similarity_head.temperatures.detach().cpu().tolist())
        except Exception:
            tau_text = "[]"
        try:
            avg_vals = train_summary["avg_acc"]
            coarse_acc = avg_vals[0]
            fine_acc = avg_vals[-1]
            ratio_value = (1.0 - fine_acc) / max(1e-8, (1.0 - coarse_acc))
            ratio_text = f"{ratio_value:.3f}"
        except Exception:
            ratio_text = "n/a"
        tree_summary = train_summary.get("tree_summary")
        tree_weight_text = "[]"
        if tree_summary and tree_summary.get("weights"):
            tree_weight_text = format_float_list(tree_summary["weights"])
        train_message = (
            f"[Epoch {epoch}] Train losses: {loss_text if loss_text else 'n/a'}; "
            f"weights: {epoch_weight_text}; ce_weights: {ce_weight_text}; avg_acc: {avg_acc_text}; acc_smooth: {smooth_acc_text}; "
            f"next_weights: {next_weight_text}; tau: {tau_text}; ratio(fine/coarse)={ratio_text}; tree_weights: {tree_weight_text}"
        )
        print(train_message)
        logger.info(train_message)

        if val_loader is not None and epoch % eval_interval == 0:
            metrics, eval_weight_stats = evaluate(model, val_loader, device, predictor, weighter, tree_weighter)
            metrics_text = format_accuracy_dict(metrics)
            if not metrics_text:
                metrics_text = "n/a"
            eval_weights_text = format_float_list(eval_weight_stats["weights"])
            eval_acc_smooth_text = format_float_list(eval_weight_stats["acc_smooth"])
            tree_eval_text = ""
            if "tree_weights" in eval_weight_stats:
                tree_eval_text = f" tree_weights: {format_float_list(eval_weight_stats['tree_weights'])}"
            validation_message = (
                f"[Epoch {epoch}] Validation metrics: {metrics_text}; "
                f"weights: {eval_weights_text}; acc_smooth: {eval_acc_smooth_text}{tree_eval_text}"
            )
            print(validation_message)
            logger.info(validation_message)
            if metrics.get("path_accuracy", 0.0) > best_path_acc:
                best_path_acc = metrics["path_accuracy"]
                checkpoint = {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "config": cfg,
                    "best_path_accuracy": best_path_acc,
                    "adaptive_weight_state": weighter.state_dict(),
                }
                ckpt_path = output_dir / "best_model.pt"
                torch.save(checkpoint, ckpt_path)
                print(f"Saved checkpoint to {ckpt_path}")
                logger.info(f"Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
