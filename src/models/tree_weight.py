from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch


class TreeAwareWeighter:
    """Computes hierarchy-aware weights based on JS residual, entropy, and priors."""

    def __init__(
        self,
        transitions: Sequence[torch.Tensor],
        class_priors: Sequence[torch.Tensor],
        cfg: Dict,
    ) -> None:
        if not transitions:
            raise ValueError("TreeAwareWeighter requires at least one transition matrix")

        self.alpha = float(cfg.get("alpha", 1.0))
        self.beta = float(cfg.get("beta", 0.5))
        self.mu = float(cfg.get("mu", 1.0))
        self.nu = float(cfg.get("nu", 0.5))
        self.delta = float(cfg.get("delta", 0.1))
        self.zeta = float(cfg.get("zeta", 0.1))
        self.metric_ema = float(cfg.get("metric_ema", 0.7))
        self.ce_ema = float(cfg.get("ce_ema", self.metric_ema))
        self.eps = float(cfg.get("eps", 1.0e-8))
        self.normalize_mode = str(cfg.get("normalize", "zscore")).lower()
        self.use_for_inference = bool(cfg.get("use_for_inference", False))
        class_freq_path = cfg.get("class_freq_path")
        freq_smoothing = float(cfg.get("freq_smoothing", 1.0e-6))

        self.device = torch.device("cpu")
        self.num_levels = len(class_priors)
        self._epoch = 0

        if class_freq_path:
            loaded = self._load_freq_file(class_freq_path, self.num_levels)
            if loaded is not None:
                class_priors = loaded

        self.info_prior: List[torch.Tensor] = []
        for prior in class_priors:
            if prior.numel() == 0:
                raise ValueError("class_priors must contain non-empty tensors")
            norm = (prior + freq_smoothing)
            norm = norm / norm.sum()
            self.info_prior.append((-norm.clamp_min(self.eps).log()).float())

        depth = torch.linspace(0.0, 1.0, steps=self.num_levels)
        self.depth_prior = depth.float()

        self.transitions: List[torch.Tensor] = []
        self.transitions_t: List[torch.Tensor] = []
        for mat in transitions:
            if mat.dim() != 2:
                raise ValueError("Transition matrices must be 2-D")
            mat = mat.float()
            self.transitions.append(mat)
            self.transitions_t.append(mat.t().contiguous())

        self._ce_sum = torch.zeros(self.num_levels, dtype=torch.float32)
        self._ce_ema_buf = torch.zeros_like(self._ce_sum)
        self._residual_ema = torch.zeros_like(self._ce_sum)
        self._entropy_ema = torch.zeros_like(self._ce_sum)
        self._info_ema = torch.zeros_like(self._ce_sum)
        self._batch_counter = 0
        self._ce_initialized = False
        self._res_initialized = False
        self._ent_initialized = False
        self._info_initialized = False

        self._weights = torch.full((self.num_levels,), 1.0 / self.num_levels, dtype=torch.float32)
        self._last_summary: Optional[Dict[str, List[float]]] = None

    # ------------------------------------------------------------------
    def to(self, device: torch.device) -> "TreeAwareWeighter":
        self.device = device
        tensors = [
            "depth_prior",
            "_ce_sum",
            "_ce_ema_buf",
            "_residual_ema",
            "_entropy_ema",
            "_info_ema",
            "_weights",
        ]
        for name in tensors:
            tensor = getattr(self, name)
            setattr(self, name, tensor.to(device))
        self.transitions = [mat.to(device) for mat in self.transitions]
        self.transitions_t = [mat.t().contiguous() for mat in self.transitions]
        self.info_prior = [prior.to(device) for prior in self.info_prior]
        return self

    # ------------------------------------------------------------------
    def begin_epoch(self, epoch: int) -> None:
        self._epoch = epoch
        self._batch_counter = 0
        self._ce_sum.zero_()

    def accumulate(self, probs_per_level: Sequence[torch.Tensor], ce_list: Sequence[torch.Tensor]) -> None:
        if not probs_per_level:
            return
        if len(probs_per_level) != self.num_levels:
            raise ValueError("Mismatch between number of levels and provided probabilities")
        device = probs_per_level[0].device
        if device != self.device:
            self.to(device)

        ce_tensor = torch.tensor(
            [float(ce.item()) for ce in ce_list], dtype=torch.float32, device=self.device
        )
        if ce_tensor.numel() != self.num_levels:
            raise ValueError("CE list length must match number of levels")
        self._ce_sum += ce_tensor
        self._batch_counter += 1

        residuals = torch.zeros(self.num_levels, dtype=torch.float32, device=self.device)
        entropies = torch.zeros_like(residuals)
        infos = torch.zeros_like(residuals)

        for level_idx, probs in enumerate(probs_per_level):
            probs = probs.detach()
            if probs.device != self.device:
                probs = probs.to(self.device)
            probs = self._normalize_distribution(probs)
            entropies[level_idx] = self._entropy(probs)
            infos[level_idx] = self._info_content(level_idx, probs)
            if level_idx < self.num_levels - 1:
                child = probs_per_level[level_idx + 1].detach()
                if child.device != self.device:
                    child = child.to(self.device)
                child = self._normalize_distribution(child)
                projected = child @ self.transitions_t[level_idx]
                projected = self._normalize_distribution(projected)
                residuals[level_idx] = self._js_divergence(probs, projected)

        residuals[-1] = 0.0

        self._update_metric(self._residual_ema, residuals, "_res_initialized", self.metric_ema)
        self._update_metric(self._entropy_ema, entropies, "_ent_initialized", self.metric_ema)
        self._update_metric(self._info_ema, infos, "_info_initialized", self.metric_ema)

    def end_epoch(self) -> Optional[Dict[str, List[float]]]:
        if self._batch_counter == 0:
            return self._last_summary

        ce_current = self._ce_sum / float(self._batch_counter)
        self._update_metric(self._ce_ema_buf, ce_current, "_ce_initialized", self.ce_ema)

        ce_mix = self.beta * self._ce_ema_buf + (1.0 - self.beta) * ce_current
        residual = self._residual_ema
        entropy = self._entropy_ema
        info = self._info_ema

        ce_norm = self._standardize(ce_mix)
        residual_norm = self._standardize(residual)
        entropy_norm = self._standardize(entropy)
        info_norm = self._standardize(info)

        combined = ce_norm + self.mu * residual_norm + self.nu * entropy_norm
        depth_term = self.depth_prior.to(self.device)
        scores = -self.alpha * combined + self.delta * depth_term + self.zeta * info_norm
        weights = torch.softmax(scores, dim=0)
        self._weights = weights.detach().clone()

        summary = {
            "weights": weights.detach().cpu().tolist(),
            "ce_mix": ce_mix.detach().cpu().tolist(),
            "ce_ema": self._ce_ema_buf.detach().cpu().tolist(),
            "residual": residual.detach().cpu().tolist(),
            "entropy": entropy.detach().cpu().tolist(),
            "info": info.detach().cpu().tolist(),
        }
        self._last_summary = summary
        return summary

    def inference_weights(self, device: torch.device) -> torch.Tensor:
        return self._weights.to(device)

    # ------------------------------------------------------------------
    def _normalize_distribution(self, probs: torch.Tensor) -> torch.Tensor:
        probs = probs.clamp_min(self.eps)
        denom = probs.sum(dim=1, keepdim=True).clamp_min(self.eps)
        return probs / denom

    def _entropy(self, probs: torch.Tensor) -> torch.Tensor:
        return (-probs * probs.log()).sum(dim=1).mean()

    def _info_content(self, level_idx: int, probs: torch.Tensor) -> torch.Tensor:
        prior = self.info_prior[level_idx]
        if prior.device != probs.device:
            prior = prior.to(probs.device)
        return (probs * prior).sum(dim=1).mean()

    def _js_divergence(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        m = 0.5 * (p + q)
        return 0.5 * (self._kl_div(p, m) + self._kl_div(q, m))

    def _kl_div(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return (p * (p.log() - q.clamp_min(self.eps).log())).sum(dim=1).mean()

    def _update_metric(self, buffer: torch.Tensor, value: torch.Tensor, flag: str, momentum: float) -> None:
        initialized = getattr(self, flag)
        if not initialized:
            buffer.copy_(value)
            setattr(self, flag, True)
        else:
            buffer.mul_(momentum).add_(value * (1.0 - momentum))

    def _standardize(self, values: torch.Tensor) -> torch.Tensor:
        mode = self.normalize_mode
        if mode == "none":
            return values
        if mode == "zscore":
            mean = values.mean()
            std = values.std(unbiased=False)
            if std.abs() < 1.0e-6:
                return torch.zeros_like(values)
            return (values - mean) / (std + self.eps)
        # default/minmax branch
        vmin = values.min()
        vmax = values.max()
        if (vmax - vmin).abs() < 1.0e-6:
            return torch.zeros_like(values)
        return (values - vmin) / (vmax - vmin + self.eps)

    def _load_freq_file(self, path_str: str, expected_levels: int) -> Optional[List[torch.Tensor]]:
        path = Path(path_str)
        if not path.exists():
            return None
        data = None
        if path.suffix.lower() == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
        elif path.suffix.lower() in {".pt", ".pth"}:
            data = torch.load(path, map_location="cpu")
        if data is None:
            return None
        tensors: List[torch.Tensor] = []
        if isinstance(data, dict):
            for idx in range(expected_levels):
                key = f"level_{idx}"
                if key not in data:
                    raise KeyError(f"Missing key {key} in class frequency file {path}")
                tensors.append(torch.tensor(data[key], dtype=torch.float32))
        elif isinstance(data, (list, tuple)):
            tensors = [torch.tensor(entry, dtype=torch.float32) for entry in data]
        else:
            raise TypeError("Unsupported class frequency format; use list or dict")
        if len(tensors) != expected_levels:
            raise ValueError(
                f"Class frequency file {path} contains {len(tensors)} levels, expected {expected_levels}"
            )
        return tensors
