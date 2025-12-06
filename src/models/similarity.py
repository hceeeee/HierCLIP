import torch
import torch.nn as nn
import torch.nn.functional as F


class SimilarityHead(nn.Module):
    """
    Computes per-level similarity logits between image embeddings and node
    embeddings with learnable temperature per hierarchy level.
    """

    def __init__(self, embed_dim: int, num_levels: int, init_tau: float = 0.07) -> None:
        super().__init__()
        if num_levels < 1:
            raise ValueError("SimilarityHead requires at least one hierarchy level.")

        init_tau = torch.full((num_levels,), float(init_tau))
        self.log_tau = nn.Parameter(init_tau.log())
        self.embed_dim = embed_dim

    @property
    def temperatures(self) -> torch.Tensor:
        return self.log_tau.exp()

    def forward(
        self,
        img_embeddings: list[torch.Tensor],
        level_embeddings: list[torch.Tensor],
    ):
        """
        Args:
            img_embeddings (list[torch.Tensor]): length L with tensors [B, D]
                containing per-level image embeddings.
            level_embeddings (list[torch.Tensor]): length L with tensors
                [C_l, D] containing node embeddings per level.

        Returns:
            list[torch.Tensor]: logits per level ordered to match
            `level_embeddings`.
        """
        if len(level_embeddings) != len(img_embeddings):
            raise ValueError("Mismatch between image and text hierarchy levels.")
        if len(level_embeddings) != self.log_tau.numel():
            raise ValueError("Mismatch between provided levels and temperature size.")

        scaled_logits: list[torch.Tensor] = []
        tau = self.temperatures
        for level_idx, (img_embed, node_embed) in enumerate(zip(img_embeddings, level_embeddings)):
            if img_embed.size(-1) != self.embed_dim:
                raise ValueError("Image embedding dimension mismatch.")
            if node_embed.size(-1) != self.embed_dim:
                raise ValueError("Node embedding dimension mismatch.")
            img_norm = F.normalize(img_embed, dim=-1)
            node_norm = F.normalize(node_embed, dim=-1)
            logits = img_norm @ node_norm.t()
            logits = logits / tau[level_idx]
            scaled_logits.append(logits)
        return scaled_logits

    def adjust_tau(self, avg_acc: torch.Tensor, epoch: int, model_cfg: dict) -> None:
        """
        Optionally adjust per-level temperatures based on difficulty ratio.
        Controlled via model_cfg['dynamic_tau'].
        """
        dyn = (model_cfg or {}).get("dynamic_tau", {})
        if not dyn or not dyn.get("enable", False):
            return
        update_every = int(dyn.get("update_every", 1))
        if update_every <= 0:
            update_every = 1
        if epoch % update_every != 0:
            return
        if self.log_tau.numel() < 2 or avg_acc.numel() < 2:
            return
        coarse_idx, fine_idx = 0, self.log_tau.numel() - 1
        coarse_acc = float(avg_acc[coarse_idx].item())
        fine_acc = float(avg_acc[fine_idx].item())
        coarse_err = 1.0 - coarse_acc
        fine_err = 1.0 - fine_acc
        ratio = fine_err / max(1e-8, coarse_err)

        step = float(dyn.get("step", 0.005))
        r_hi = float(dyn.get("ratio_high", 1.25))
        r_lo = float(dyn.get("ratio_low", 0.95))
        fr = dyn.get("fine_range", [0.04, 0.07])
        cr = dyn.get("coarse_range", [0.06, 0.10])
        f_lo = float(fr[0]) if isinstance(fr, (list, tuple)) and len(fr) >= 2 else 0.04
        f_hi = float(fr[1]) if isinstance(fr, (list, tuple)) and len(fr) >= 2 else 0.07
        c_lo = float(cr[0]) if isinstance(cr, (list, tuple)) and len(cr) >= 2 else 0.06
        c_hi = float(cr[1]) if isinstance(cr, (list, tuple)) and len(cr) >= 2 else 0.10

        tau = self.temperatures.detach().clone()
        # Make fine sharper when harder; make coarse smoother
        if ratio >= r_hi:
            tau[fine_idx] = max(f_lo, float(tau[fine_idx].item()) - step)
            tau[coarse_idx] = min(c_hi, float(tau[coarse_idx].item()) + step)
        elif ratio <= r_lo:
            tau[fine_idx] = min(f_hi, float(tau[fine_idx].item()) + step)
            tau[coarse_idx] = max(c_lo, float(tau[coarse_idx].item()) - step)

        with torch.no_grad():
            self.log_tau.data = torch.as_tensor(tau, dtype=self.log_tau.dtype, device=self.log_tau.device).log()
