from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import torch
import yaml
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from src.datasets import get_dataset_entry
from src.datasets.imagenet_subsets import IMAGENET_SUBSETS
from src.inference import PathWeightedPredictor
from src.models import AdaptiveHierarchicalWeighter, HierCLIP, HierCLIPConfig, TreeAwareWeighter
from src.utils.data import build_dataset_transforms, resolve_dataset_name
from src.utils.logging import format_accuracy_dict
from hgclip.clip import clip


def parse_args():
    parser = argparse.ArgumentParser(description="HierCLIP evaluation")
    parser.add_argument("--config", required=True, type=str, help="Config used for training.")
    parser.add_argument("--checkpoint", required=True, type=str, help="Path to checkpoint file.")
    parser.add_argument("--device", default=None, type=str, help="Override device.")
    parser.add_argument(
        "--dataset",
        default=None,
        type=str,
        help="Dataset override (cifar100, tieredimagenet, pets, food101, fgvc_aircraft, or ImageNet subsets).",
    )
    return parser.parse_args()


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def format_float_list(values: List[float]) -> str:
    if not values:
        return "[]"
    return "[" + ", ".join(f"{v:.4f}" for v in values) + "]"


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
    level_nodes = getattr(hierarchy_spec, "level_node_ids", [])
    class_levels = getattr(hierarchy_spec, "class_levels", [])
    class_names = getattr(hierarchy_spec, "class_names", [])
    if level_nodes and class_levels:
        class_sizes = [int(level_nodes[level_id].numel()) for level_id in class_levels]
    elif class_names:
        class_sizes = [len(names) for names in class_names]
    else:
        raise ValueError("Unable to determine class sizes from hierarchy specification")

    counts = [torch.zeros(size, dtype=torch.float64) for size in class_sizes]
    iterable = indices if indices is not None else range(len(base_dataset))
    for idx in iterable:
        sample = base_dataset[idx]
        labels = sample["labels"]
        for level_idx in range(min(len(class_sizes), labels.shape[-1])):
            counts[level_idx][int(labels[level_idx])] += 1.0
    priors: List[torch.Tensor] = []
    for count in counts:
        prior = (count + eps) / (count.sum() + eps * count.numel())
        priors.append(prior.float())
    return priors


@torch.no_grad()
def compute_tree_weights(
    model: HierCLIP,
    dataloader: DataLoader,
    device: torch.device,
    tree_weighter: TreeAwareWeighter,
) -> Optional[Dict[str, List[float]]]:
    tree_weighter.begin_epoch(0)
    model.eval()
    for batch in dataloader:
        images = batch["image"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(images)
        logits_per_level: List[torch.Tensor] = outputs["logits_per_level"]
        probs_per_level = [F.softmax(logits, dim=-1) for logits in logits_per_level]
        ce_list = [
            F.cross_entropy(logits, labels[:, level_idx], reduction="mean")
            for level_idx, logits in enumerate(logits_per_level)
        ]
        tree_weighter.accumulate(probs_per_level, ce_list)

    summary = tree_weighter.end_epoch()
    return summary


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


@torch.no_grad()
def evaluate(
    model: HierCLIP,
    dataloader: DataLoader,
    device: torch.device,
    predictor: PathWeightedPredictor,
    weighter: AdaptiveHierarchicalWeighter,
    tree_weighter: Optional[TreeAwareWeighter] = None,
) -> Dict[str, float]:
    model.eval()
    total_samples = 0
    per_level_correct = None
    path_correct = 0.0
    leaf_correct = 0.0
    base_weights = weighter.inference_weights(device)
    tree_weights = tree_weighter.inference_weights(device) if tree_weighter is not None else None
    if tree_weighter is not None and tree_weighter.use_for_inference:
        inference_weights = tree_weights
    else:
        inference_weights = base_weights

    for batch in dataloader:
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

    metrics = {}
    if total_samples > 0 and per_level_correct is not None:
        metrics.update(
            {f"level_{idx}_acc": correct / total_samples for idx, correct in enumerate(per_level_correct)}
        )
        metrics["leaf_accuracy"] = leaf_correct / total_samples
        metrics["path_accuracy"] = path_correct / total_samples
    return metrics


def main():
    args = parse_args()
    cfg = load_config(args.config)

    dataset_name = resolve_dataset_name(cfg, args.dataset)
    device_name = args.device or cfg.get("device", "cuda")
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")

    clip_model, preprocess = clip.load(cfg["model"]["clip_backbone"], device=device, jit=False)
    _, eval_transform = build_dataset_transforms(cfg, dataset_name, preprocess)
    dataset_cfg = cfg["dataset"]
    dataset_entry = get_dataset_entry(dataset_name)
    dataset_kwargs = {
        "root": dataset_cfg.get("root"),
        "split": "val" if dataset_name in IMAGENET_SUBSETS else "test",
        "transform": eval_transform,
        "download": dataset_cfg.get("download", False),
        "hierarchy_spec": None,
    }
    if dataset_name in IMAGENET_SUBSETS:
        domain = str(dataset_cfg.get("domain", "source")).lower()
        # [Added: hierarchical ImageNet subset support]
        dataset_kwargs["domain"] = domain
    test_dataset = dataset_entry["dataset_cls"](**dataset_kwargs)
    hierarchy_spec = test_dataset.hierarchy_spec
    model = build_model(cfg, device, hierarchy_spec, clip_model)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state"])

    aw_cfg = cfg.get("model", {}).get("adaptive_weight", {})
    warmup_epochs = aw_cfg.get("warmup_epochs", 5)
    weighter = AdaptiveHierarchicalWeighter(
        num_levels=len(model.class_levels),
        warmup_epochs=warmup_epochs,
        device=device,
    )
    weighter.to(device)
    if "adaptive_weight_state" in checkpoint:
        weighter.load_state_dict(checkpoint["adaptive_weight_state"])

    batch_size = dataset_cfg.get("batch_size", 128)
    num_workers = dataset_cfg.get("num_workers", 4)
    pin_memory = bool(dataset_cfg.get("pin_memory", True))
    persistent_workers = bool(dataset_cfg.get("persistent_workers", num_workers > 0))
    prefetch_factor = dataset_cfg.get("prefetch_factor")
    loader_kwargs: Dict[str, object] = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": persistent_workers if num_workers > 0 else False,
    }
    if num_workers > 0 and prefetch_factor is not None:
        loader_kwargs["prefetch_factor"] = int(prefetch_factor)

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        **loader_kwargs,
    )

    tree_cfg = cfg.get("model", {}).get("tree_weight", {}) if isinstance(cfg.get("model", {}), dict) else {}
    tree_weighter: Optional[TreeAwareWeighter] = None
    if tree_cfg.get("enable", False):
        class_priors = _compute_class_priors(test_loader.dataset, hierarchy_spec)
        tree_weighter = TreeAwareWeighter(hierarchy_spec.transitions, class_priors, tree_cfg)
        tree_weighter.to(device)
        compute_tree_weights(model, test_loader, device, tree_weighter)

    inference_cfg = cfg.get("inference", {})
    predictor = PathWeightedPredictor(
        paths=model.paths.to(device),
        beam_size=inference_cfg.get("beam_size"),
    )  # [MODIFIED FOR GLOBAL PATH LOG SCORING]
    metrics = evaluate(
        model,
        test_loader,
        device,
        predictor,
        weighter,
        tree_weighter=tree_weighter,
    )
    weight_text = format_float_list(weighter.inference_weights(device).cpu().tolist())
    smooth_acc_text = format_float_list(weighter.smoothed_accuracy().cpu().tolist())
    print(f"[Evaluation] {format_accuracy_dict(metrics)} | weights={weight_text} | acc_smooth={smooth_acc_text}")


if __name__ == "__main__":
    main()
