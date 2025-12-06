from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


def _build_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "elu":
        return nn.ELU()
    if name == "none":
        return nn.Identity()
    raise ValueError(f"Unsupported activation '{name}'.")


class _HRHVPBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float,
        gate_hidden_dim: Optional[int],
        activation: str,
        residual: bool,
    ) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        if gate_hidden_dim is not None and gate_hidden_dim > 0:
            self.gate_proj = nn.Sequential(
                nn.Linear(2 * embed_dim, gate_hidden_dim),
                _build_activation(activation),
                nn.Linear(gate_hidden_dim, embed_dim),
            )
        else:
            self.gate_proj = nn.Linear(2 * embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.layer_norm = nn.LayerNorm(embed_dim)
        self.residual = residual

    def forward(
        self,
        features: torch.Tensor,
        order: torch.Tensor,
        query_vector: torch.Tensor,
    ) -> torch.Tensor:
        if features.ndim != 2:
            raise ValueError("features must be a 2D tensor [N, D].")
        base_features = features
        updated = base_features.clone()
        zero_context = torch.zeros(
            base_features.shape[1],
            dtype=base_features.dtype,
            device=base_features.device,
        )
        total_nodes = order.numel()
        for pos in range(total_nodes):
            idx = int(order[pos].item())
            h_l = base_features[idx]
            if pos == 0:
                attn_out = zero_context
            else:
                prev_idx = order[:pos]
                prev_feats = torch.index_select(base_features, 0, prev_idx)
                h_expand = h_l.unsqueeze(0).expand(prev_feats.shape[0], -1)
                concat = torch.cat([h_expand, prev_feats], dim=-1)
                scores = torch.matmul(concat, query_vector)
                weights = torch.softmax(scores, dim=0)
                context = torch.sum(weights.unsqueeze(-1) * prev_feats, dim=0)
                query = h_l.unsqueeze(0).unsqueeze(0)
                key = context.unsqueeze(0).unsqueeze(0)
                value = key
                attn_out, _ = self.attention(query, key, value, need_weights=False)
                attn_out = attn_out.squeeze(0).squeeze(0)

            gate_input = torch.cat([h_l, attn_out], dim=-1)
            gate = torch.sigmoid(self.gate_proj(gate_input))
            residual = h_l if self.residual else zero_context
            fused = residual + self.dropout(gate * attn_out)
            updated[idx] = self.layer_norm(fused)

        return updated


class TextHRHVP(nn.Module):
    """
    Hierarchical Relation-based Hierarchical Visual-style Propagation (TextHRHVP).
    Aggregates text embeddings across hierarchy levels using a shared relation query,
    attention over upper-level features, and gated residual fusion.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        activation: str = "elu",
        residual: bool = True,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("TextHRHVP requires at least one propagation layer.")
        if in_dim != out_dim:
            raise ValueError("TextHRHVP expects matching input and output dimensions.")
        if num_heads < 1:
            raise ValueError("num_heads must be positive.")
        if in_dim % num_heads != 0:
            raise ValueError("in_dim must be divisible by num_heads.")

        self.embed_dim = in_dim
        self.num_layers = num_layers
        self.residual = residual

        gate_hidden_dim: Optional[int] = hidden_dim if hidden_dim > 0 else None
        self.blocks = nn.ModuleList(
            [
                _HRHVPBlock(
                    embed_dim=in_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    gate_hidden_dim=gate_hidden_dim,
                    activation=activation,
                    residual=residual,
                )
                for _ in range(num_layers)
            ]
        )

        self.global_query = nn.Parameter(torch.empty(2 * in_dim))
        nn.init.normal_(self.global_query, mean=0.0, std=0.02)

    def forward(
        self,
        graph,
        features: torch.Tensor,
        level_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Args:
            graph: Unused placeholder to maintain interface compatibility with previous aggregators.
            features: Tensor of shape [N, D] containing text embeddings per node.
            level_ids: Long tensor of shape [N] with hierarchy level indices.

        Returns:
            node_features: Tensor [N, D] with propagated node embeddings.
            level_embeddings: list of tensors containing embeddings per hierarchy level.
        """
        del graph  # graph is not required for HR-HVP propagation.

        if features.ndim != 2:
            raise ValueError("features must be a 2D tensor [N, D].")
        if level_ids.ndim != 1:
            raise ValueError("level_ids must be a 1D tensor.")
        if features.shape[0] != level_ids.shape[0]:
            raise ValueError("features and level_ids must have matching first dimension.")
        if features.shape[1] != self.embed_dim:
            raise ValueError("features dimensionality must equal configured embed_dim.")

        level_ids_device = level_ids.to(features.device)
        order = self._build_level_order(level_ids_device)

        propagated = features
        for block in self.blocks:
            propagated = block(propagated, order, self.global_query)

        unique_levels = torch.unique(level_ids_device, sorted=True).tolist()
        level_embeddings = [propagated[level_ids_device == lvl] for lvl in unique_levels]

        return propagated, level_embeddings

    def _build_level_order(self, level_ids: torch.Tensor) -> torch.Tensor:
        unique_levels = torch.unique(level_ids, sorted=True)
        indices = [
            torch.nonzero(level_ids == lvl, as_tuple=True)[0] for lvl in unique_levels
        ]
        return torch.cat(indices, dim=0)
