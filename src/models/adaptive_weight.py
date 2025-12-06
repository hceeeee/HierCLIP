from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch

ALPHA_WEIGHT: float = 3.0
BETA: float = 0.8


def compute_accuracy_based_weights(
    acc_list: Sequence[float] | torch.Tensor,
    alpha_weight: float = ALPHA_WEIGHT,
    beta: float = BETA,
    prev_acc: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute accuracy-normalized layer weights with exponential temperature scaling and
    moving-average smoothing.
    """
    if isinstance(acc_list, torch.Tensor):
        acc = acc_list.to(dtype=torch.float32)
    else:
        acc = torch.tensor(acc_list, dtype=torch.float32)

    if prev_acc is not None:
        device = prev_acc.device
        acc = acc.to(device)
        prev = prev_acc.to(device)
        acc = beta * prev + (1.0 - beta) * acc
    else:
        device = acc.device
        acc = acc.to(device)

    weights = torch.exp(alpha_weight * acc)
    weights = weights / (weights.sum() + 1e-8)
    return weights, acc


@dataclass
class AdaptiveWeighterState:
    """Holds diagnostic information for logging after each epoch."""

    epoch_weights: torch.Tensor
    avg_acc: torch.Tensor
    acc_smooth: torch.Tensor
    next_epoch_weights: torch.Tensor


class AdaptiveHierarchicalWeighter:
    """
    Implements Adaptive Hierarchical Weighting (AHW) driven by per-level accuracies.

    The algorithm tracks an exponential moving average of per-level accuracies
    (controlled by ``beta``) and converts the smoothed accuracies into weights via
    exponential temperature scaling (temperature ``alpha_weight``). During an initial warm-up
    period the module falls back to uniform weights to stabilise training.
    """

    def __init__(
        self,
        num_levels: int,
        warmup_epochs: int = 5,
        device: Optional[torch.device] = None,
    ) -> None:
        self.num_levels = num_levels
        self.alpha_weight = ALPHA_WEIGHT
        self.beta = BETA
        self.warmup_epochs = warmup_epochs
        self.device = device

        self._uniform = torch.full((num_levels,), 1.0 / num_levels, dtype=torch.float32)
        if device is not None:
            self._uniform = self._uniform.to(device)

        self._acc_smooth = torch.zeros(num_levels, dtype=torch.float32, device=device)
        self._initialized = False
        self._epoch = 0

        self._epoch_weights = self._uniform.clone()
        self._next_weights = self._uniform.clone()
        self._accumulator = torch.zeros(num_levels, dtype=torch.float32, device=device)
        self._batch_counter = 0
        self._last_avg_acc = torch.zeros(num_levels, dtype=torch.float32, device=device)

    def to(self, device: torch.device) -> "AdaptiveHierarchicalWeighter":
        """
        Moves stored tensors to the specified device.
        """
        self.device = device
        for attr in ["_uniform", "_acc_smooth", "_epoch_weights", "_next_weights", "_accumulator", "_last_avg_acc"]:
            tensor = getattr(self, attr)
            setattr(self, attr, tensor.to(device))
        return self

    def begin_epoch(self, epoch: int) -> torch.Tensor:
        """
        Prepares the module for a new training epoch and returns the weights that
        should be used throughout the epoch.
        """
        self._epoch = epoch
        if epoch <= self.warmup_epochs or not self._initialized:
            self._epoch_weights = self._uniform.clone()
        else:
            weights, _ = compute_accuracy_based_weights(
                self._acc_smooth,
                alpha_weight=self.alpha_weight,
                beta=self.beta,
                prev_acc=None,
            )
            self._epoch_weights = weights

        self._accumulator.zero_()
        self._batch_counter = 0
        return self._epoch_weights.detach()

    def accumulate(self, per_level_accuracies: List[torch.Tensor | float]) -> None:
        """
        Accumulates per-level accuracy statistics for the current epoch.
        """
        if not per_level_accuracies:
            return
        values = []
        for acc in per_level_accuracies:
            if isinstance(acc, torch.Tensor):
                values.append(float(acc.detach().item()))
            else:
                values.append(float(acc))
        values = torch.tensor(values, dtype=torch.float32, device=self._accumulator.device)
        self._accumulator += values
        self._batch_counter += 1

    def end_epoch(self) -> AdaptiveWeighterState:
        """
        Finalises the epoch, updates the smoothed accuracies, and computes weights
        that will be used for the next epoch.
        """
        previously_initialized = self._initialized
        if self._batch_counter > 0:
            avg_acc = self._accumulator / float(self._batch_counter)
            self._last_avg_acc = avg_acc.clone()
        else:
            avg_acc = self._last_avg_acc.clone()

        next_epoch = self._epoch + 1

        prev_acc = self._acc_smooth if previously_initialized else None
        next_weights, smoothed = compute_accuracy_based_weights(
            avg_acc,
            alpha_weight=self.alpha_weight,
            beta=self.beta,
            prev_acc=prev_acc,
        )
        self._acc_smooth = smoothed
        self._initialized = True

        if self._epoch < self.warmup_epochs:
            self._next_weights = self._uniform.clone()
        else:
            self._next_weights = next_weights

        return AdaptiveWeighterState(
            epoch_weights=self._epoch_weights.detach().clone(),
            avg_acc=avg_acc.detach().clone(),
            acc_smooth=self._acc_smooth.detach().clone(),
            next_epoch_weights=self._next_weights.detach().clone(),
        )

    def weights_for_batch(
        self,
        batch_size: int,
        device: torch.device,
        *,
        current_epoch: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Returns the weights to apply to the current batch.
        """
        if current_epoch is not None and current_epoch != self._epoch:
            self.begin_epoch(current_epoch)
        weights = self._epoch_weights.to(device)
        return weights.unsqueeze(0).expand(batch_size, -1).detach()

    def inference_weights(self, device: torch.device) -> torch.Tensor:
        """
        Returns the latest available weights for evaluation/inference.
        """
        return self._next_weights.to(device).detach()

    def smoothed_accuracy(self) -> torch.Tensor:
        """
        Returns the current smoothed accuracy estimates.
        """
        return self._acc_smooth.detach().clone()

    def state_dict(self) -> Dict[str, torch.Tensor]:
        """
        Serialises the internal state for checkpointing.
        """
        return {
            "acc_smooth": self._acc_smooth.detach().cpu(),
            "initialized": torch.tensor(int(self._initialized)),
            "epoch": torch.tensor(self._epoch),
            "next_weights": self._next_weights.detach().cpu(),
            "last_avg_acc": self._last_avg_acc.detach().cpu(),
        }

    def load_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        """
        Restores the internal state from a checkpoint.
        """
        device = self.device or self._uniform.device
        acc_key = "acc_smooth" if "acc_smooth" in state else "ce_smooth"
        self._acc_smooth = state.get(acc_key, self._uniform.cpu()).to(device)
        self._initialized = bool(state.get("initialized", torch.tensor(0)).item())
        self._epoch = int(state.get("epoch", torch.tensor(0)).item())
        self._next_weights = state.get("next_weights", self._uniform.cpu()).to(device)
        last_avg_key = "last_avg_acc" if "last_avg_acc" in state else "last_avg_ce"
        self._last_avg_acc = state.get(last_avg_key, self._acc_smooth.cpu()).to(device)
        if self._epoch <= self.warmup_epochs or not self._initialized:
            self._epoch_weights = self._uniform.clone()
        else:
            weights, _ = compute_accuracy_based_weights(
                self._acc_smooth,
                alpha_weight=self.alpha_weight,
                beta=self.beta,
                prev_acc=None,
            )
            self._epoch_weights = weights
