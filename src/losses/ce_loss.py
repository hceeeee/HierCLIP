from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F


def temperature_weighted_ce_loss(
    logits_list: Sequence[torch.Tensor],
    targets_list: Sequence[torch.Tensor],
    *,
    alpha_loss: float = 3.0,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute a temperature-weighted hierarchical cross entropy loss.

    Args:
        logits_list: sequence of [B, C_l] tensors containing logits for each hierarchy level.
        targets_list: sequence of [B] tensors with integer labels per hierarchy level.
        alpha_loss: temperature coefficient controlling weighting sharpness.
        eps: numerical stability constant to avoid division by zero.

    Returns:
        weighted_ce: scalar loss aggregated across levels.
        weights: detached tensor of per-level weights used in aggregation.
    """
    if len(logits_list) != len(targets_list):
        raise ValueError("logits_list and targets_list must have the same length.")

    ce_values: list[torch.Tensor] = []
    for logits, targets in zip(logits_list, targets_list):
        if logits.ndim != 2:
            raise ValueError("Logits tensor must have shape [B, C].")
        if targets.ndim != 1:
            raise ValueError("Targets tensor must have shape [B].")
        ce = F.cross_entropy(logits, targets, reduction="mean")
        ce_values.append(ce)

    if not ce_values:
        raise ValueError("Received empty logits_list / targets_list for CE computation.")

    ce_tensor = torch.stack(ce_values)
    weights = torch.exp(alpha_loss * ce_tensor)
    weights = weights / (weights.sum() + eps)
    weighted_ce = (weights * ce_tensor).sum()
    return weighted_ce, weights.detach()
