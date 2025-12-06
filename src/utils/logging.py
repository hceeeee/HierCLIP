from __future__ import annotations

from typing import Dict


def format_loss_dict(losses: Dict[str, float]) -> str:
    parts = [f"{key}={value:.4f}" for key, value in losses.items()]
    return ", ".join(parts)


def format_accuracy_dict(metrics: Dict[str, float]) -> str:
    formatted = []
    for key, value in metrics.items():
        if isinstance(value, float):
            formatted.append(f"{key}={value:.4f}")
    return ", ".join(formatted)
