from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

LOG_EPS = 1e-8  # [MODIFIED FOR GLOBAL PATH LOG SCORING]


def _build_parent_children(paths: torch.Tensor, mask: torch.Tensor) -> List[Dict[int, List[int]]]:
    """
    Builds a parent->children mapping that respects per-path level masks. Only
    levels where mask == 1 for both parent and child contribute edges, enabling
    variable-length paths.
    """
    levels = paths.shape[1]
    parent_children: List[Dict[int, List[int]]] = []
    mask_np = mask.cpu().numpy()
    for level in range(levels - 1):
        mapping = defaultdict(set)
        for idx, path in enumerate(paths.tolist()):
            if not mask_np[idx, level] or not mask_np[idx, level + 1]:
                continue
            parent = path[level]
            child = path[level + 1]
            mapping[parent].add(child)
        parent_children.append({k: sorted(list(v)) for k, v in mapping.items()})
    return parent_children


class PathWeightedPredictor:
    """
    Scores legal paths using weighted per-level logits and selects the maximum.
    Supports exhaustive enumeration and optional beam search.
    """

    def __init__(
        self,
        paths: torch.Tensor,
        beam_size: Optional[int] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> None:  # [MODIFIED FOR GLOBAL PATH LOG SCORING]
        if paths.ndim != 2:
            raise ValueError("paths tensor must have shape [num_paths, num_levels].")
        self.paths = paths.long()
        self.beam_size = beam_size
        if mask is None:
            mask = torch.ones_like(self.paths, dtype=torch.float32)
        if mask.shape != self.paths.shape:
            raise ValueError("mask must have the same shape as paths.")
        self.mask = mask.float()
        self._all_levels_active = bool(torch.all(self.mask == 1).item())
        # [MODIFIED FOR GLOBAL PATH LOG SCORING] Global log scoring is now enforced for all inference modes.
        self.parent_to_children = _build_parent_children(self.paths, self.mask)
        self.path_lookup = {
            tuple(path): idx for idx, path in enumerate(self.paths.tolist())
        }

    def _stable_log_probs(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)  # [MODIFIED FOR GLOBAL PATH LOG SCORING]
        return torch.log(probs.clamp_min(LOG_EPS))  # [MODIFIED FOR GLOBAL PATH LOG SCORING]

    def __call__(
        self,
        logits_per_level: List[torch.Tensor],
        weights: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        use_enumerate = self.beam_size is None or self.beam_size >= self.paths.shape[0] or not self._all_levels_active
        if use_enumerate:
            best_scores, best_indices = self._enumerate(logits_per_level, weights)
        else:
            best_scores, best_indices = self._beam_search(logits_per_level, weights)

        best_paths = self.paths[best_indices]
        per_level_preds = [
            F.softmax(logits, dim=-1).argmax(dim=1)  # [MODIFIED FOR GLOBAL PATH LOG SCORING]
            for logits in logits_per_level
        ]
        return {
            "best_paths": best_paths,
            "best_indices": best_indices,
            "best_scores": best_scores,
            "per_level_top1": per_level_preds,
        }

    def _enumerate(self, logits_per_level: List[torch.Tensor], weights: torch.Tensor):
        batch_size = logits_per_level[0].shape[0]
        num_paths, num_levels = self.paths.shape
        device = logits_per_level[0].device
        scores = torch.zeros(batch_size, num_paths, device=device)
        denom = torch.zeros(batch_size, num_paths, device=device)
        for level in range(num_levels):
            logits = logits_per_level[level]
            log_probs = self._stable_log_probs(logits)  # [MODIFIED FOR GLOBAL PATH LOG SCORING]
            path_indices = self.paths[:, level].to(device)
            level_scores = log_probs.index_select(1, path_indices)  # [MODIFIED FOR GLOBAL PATH LOG SCORING]
            level_weight = weights[:, level].unsqueeze(1)
            level_mask = self.mask[:, level].to(device).unsqueeze(0)
            weighted_scores = level_weight * level_scores * level_mask
            scores = scores + weighted_scores
            denom = denom + level_weight * level_mask
        denom = denom.clamp_min(LOG_EPS)
        scores = scores / denom
        best_scores, best_indices = scores.max(dim=1)
        return best_scores, best_indices

    def _beam_search(self, logits_per_level: List[torch.Tensor], weights: torch.Tensor):
        batch_size = logits_per_level[0].shape[0]
        num_levels = len(logits_per_level)
        beam_size = self.beam_size
        device = logits_per_level[0].device

        # Level 0 initial beams
        initial_logits = logits_per_level[0]
        level0_log_probs = self._stable_log_probs(initial_logits)  # [MODIFIED FOR GLOBAL PATH LOG SCORING]
        mask0 = self.mask[:, 0].to(device).unsqueeze(0)
        level0_weights = weights[:, 0].unsqueeze(1) * mask0  # [MODIFIED FOR GLOBAL PATH LOG SCORING]
        level0_scores = torch.where(
            mask0 > 0, level0_weights * level0_log_probs, torch.full_like(level0_log_probs, float("-inf"))
        )  # [MODIFIED FOR GLOBAL PATH LOG SCORING]
        top_scores, top_indices = level0_scores.topk(beam_size, dim=1)
        beam_paths = top_indices.unsqueeze(-1)  # [B, beam, 1]
        beam_scores = top_scores  # numerator [B, beam]
        beam_denoms = level0_weights.expand_as(top_scores)  # denominator [B, beam]

        for level in range(1, num_levels):
            current_children = self.parent_to_children[level - 1]
            logits = logits_per_level[level]
            log_probs = self._stable_log_probs(logits)  # [MODIFIED FOR GLOBAL PATH LOG SCORING]
            level_weight = weights[:, level]
            level_mask = self.mask[:, level].to(device)

            new_scores = []
            new_denoms = []
            new_paths = []
            for b in range(batch_size):
                candidates = []
                for beam_idx in range(beam_paths.shape[1]):
                    prefix = beam_paths[b, beam_idx]
                    parent = int(prefix[-1])
                    if parent not in current_children:
                        continue
                    for child in current_children[parent]:
                        child_mask = level_mask[child]
                        child_weight = level_weight[b] * child_mask
                        child_score = beam_scores[b, beam_idx] + child_weight * log_probs[b, child]  # [MODIFIED FOR GLOBAL PATH LOG SCORING]
                        child_denom = beam_denoms[b, beam_idx] + child_weight
                        candidates.append(
                            (
                                child_score,
                                child_denom,
                                torch.cat([prefix, torch.tensor([child], device=device)]),
                            )
                        )
                if not candidates:
                    # fallback to argmax if no valid children (degenerate case)
                    best_child = log_probs[b].argmax().item()  # [MODIFIED FOR GLOBAL PATH LOG SCORING]
                    candidates.append(
                        (
                            beam_scores[b].max() + level_weight[b] * log_probs[b, best_child],  # [MODIFIED FOR GLOBAL PATH LOG SCORING]
                            beam_denoms[b].max() + level_weight[b],
                            torch.cat([beam_paths[b, beam_scores[b].argmax()], torch.tensor([best_child], device=device)]),
                        )
                    )
                # Rank by averaged score (numerator/denominator) to reflect weighted-average objective
                scored = []
                for num_score, denom_score, path in candidates:
                    denom_safe = max(float(LOG_EPS), float(denom_score))
                    scored.append((num_score / denom_safe, num_score, denom_score, path))
                scored.sort(key=lambda x: float(x[0]), reverse=True)
                top = scored[:beam_size]
                new_scores.append(torch.stack([entry[1] for entry in top]))
                new_denoms.append(torch.stack([entry[2] for entry in top]))
                new_paths.append(torch.stack([entry[3] for entry in top]))
            beam_scores = torch.stack(new_scores, dim=0)
            beam_denoms = torch.stack(new_denoms, dim=0)
            beam_paths = torch.stack(new_paths, dim=0)

        best_scores = beam_scores[:, 0] / torch.clamp(beam_denoms[:, 0], min=LOG_EPS)
        indices = []
        for b in range(batch_size):
            key = tuple(beam_paths[b, 0].tolist())
            indices.append(self.path_lookup.get(key, 0))
        return best_scores, torch.tensor(indices, device=device, dtype=torch.long)
