from __future__ import annotations

from typing import Dict, List

import torch


def per_level_accuracy(per_level_predictions: List[torch.Tensor], labels: torch.Tensor) -> List[torch.Tensor]:
    accuracies = []
    for level_idx, preds in enumerate(per_level_predictions):
        correct = (preds == labels[:, level_idx]).float().mean()
        accuracies.append(correct)
    return accuracies


def full_path_accuracy(predicted_paths: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    match = (predicted_paths == labels).all(dim=1)
    return match.float().mean()


def compute_metrics(
    per_level_predictions: List[torch.Tensor],
    predicted_paths: torch.Tensor,
    labels: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    per_level_acc = per_level_accuracy(per_level_predictions, labels)
    metrics = {
        "per_level": per_level_acc,
        "leaf_accuracy": per_level_acc[-1],
        "path_accuracy": full_path_accuracy(predicted_paths, labels),
    }
    return metrics
