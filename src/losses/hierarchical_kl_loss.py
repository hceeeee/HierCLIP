from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F


def hierarchical_kl_loss(
    Pg: torch.Tensor,
    Pf: torch.Tensor,
    mapping: Sequence[int] | torch.Tensor,
) -> torch.Tensor:
    """
    Hierarchical consistency loss between coarse- and fine-grained predictions.

    Args:
        Pg: Tensor [B, m] with coarse-level probabilities.
        Pf: Tensor [B, n] with fine-level probabilities.
        mapping: Length-n sequence mapping each fine class to its coarse index.

    Returns:
        Scalar tensor containing the bidirectional KL divergence.
    """
    if Pg.ndim != 2 or Pf.ndim != 2:
        raise ValueError("Pg and Pf must be 2D tensors [B, C].")
    if Pg.shape[0] != Pf.shape[0]:
        raise ValueError("Pg and Pf must share the same batch dimension.")

    mapping_tensor = torch.as_tensor(mapping, device=Pg.device, dtype=torch.long)
    if mapping_tensor.ndim != 1:
        raise ValueError("mapping must be a 1D sequence of indices.")
    if mapping_tensor.numel() != Pf.shape[1]:
        raise ValueError("mapping length must match the number of fine classes.")

    eps = 1e-8
    Pg_to_f = torch.index_select(Pg, dim=1, index=mapping_tensor)
    Pg_to_f_norm = F.softmax(Pg_to_f, dim=1)
    Pf_clamped = Pf.clamp_min(eps)
    L_fg = F.kl_div(torch.log(Pf_clamped), Pg_to_f_norm, reduction="batchmean")

    B, m = Pg.shape
    Pf_to_g = torch.zeros(B, m, device=Pf.device, dtype=Pf.dtype)
    expanded_mapping = mapping_tensor.unsqueeze(0).expand(B, -1)
    Pf_to_g.scatter_add_(1, expanded_mapping, Pf)
    Pf_to_g_norm = F.softmax(Pf_to_g, dim=1)
    Pg_clamped = Pg.clamp_min(eps)
    L_gf = F.kl_div(torch.log(Pg_clamped), Pf_to_g_norm, reduction="batchmean")

    return L_fg + L_gf
