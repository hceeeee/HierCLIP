import torch
import torch.nn as nn


class VisualHierarchicalAttention(nn.Module):
    """
    Extracts hierarchy-aware visual embeddings from CLIP feature maps using
    per-level learnable queries followed by cross-level propagation.
    """

    def __init__(
        self,
        num_levels: int,
        feature_dim: int,
        embed_dim: int,
        num_heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if num_levels < 1:
            raise ValueError("VisualHierarchicalAttention requires at least one level.")

        self.num_levels = num_levels
        if feature_dim != embed_dim:
            self.input_proj = nn.Linear(feature_dim, embed_dim)
        else:
            self.input_proj = nn.Identity()

        self.feature_norm = nn.LayerNorm(embed_dim)
        self.level_queries = nn.Parameter(torch.randn(num_levels, embed_dim))

        self.self_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.output_norm = nn.LayerNorm(embed_dim)
        self.shared_dependency = nn.Parameter(torch.randn(embed_dim * 2))  # [MODIFIED: shared weight w and original feature dependency in GR-HVP]

    def forward(self, feature_map: torch.Tensor) -> list[torch.Tensor]:
        """
        Args:
            feature_map: Tensor of shape [B, N, D_in] representing the CLIP image
                feature map flattened across spatial dimensions.

        Returns:
            List of tensors [z_1', ..., z_L'] with each tensor of shape [B, D]
            corresponding to the propagated per-level visual embeddings.
        """
        if feature_map.ndim != 3:
            raise ValueError("feature_map must be a 3D tensor [B, N, D].")

        batch_size, _, _ = feature_map.shape
        features = self.input_proj(feature_map)
        features = self.feature_norm(features)

        raw_level_embeddings: list[torch.Tensor] = []  # [MODIFIED FOR ORIGINAL FEATURE AGGREGATION IN GR-HVP]  # [MODIFIED: shared weight w and original feature dependency in GR-HVP]
        for level_idx in range(self.num_levels):
            query = self.level_queries[level_idx].unsqueeze(0).expand(batch_size, -1)
            query = query.unsqueeze(1)  # [B, 1, D]
            attn_out, _ = self.self_attn(query, features, features)
            raw_level_embeddings.append(attn_out.squeeze(1))  # [MODIFIED FOR ORIGINAL FEATURE AGGREGATION IN GR-HVP]  # [MODIFIED: shared weight w and original feature dependency in GR-HVP]

        propagated: list[torch.Tensor] = []
        for level_idx, raw_embedding in enumerate(raw_level_embeddings):  # [MODIFIED FOR ORIGINAL FEATURE AGGREGATION IN GR-HVP]  # [MODIFIED: shared weight w and original feature dependency in GR-HVP]
            if level_idx == 0:
                propagated.append(self.output_norm(raw_embedding))  # [MODIFIED FOR ORIGINAL FEATURE AGGREGATION IN GR-HVP]  # [MODIFIED: shared weight w and original feature dependency in GR-HVP]
                continue

            prev_raw = torch.stack(raw_level_embeddings[:level_idx], dim=1)  # [MODIFIED FOR ORIGINAL FEATURE AGGREGATION IN GR-HVP]  # [MODIFIED: shared weight w and original feature dependency in GR-HVP]
            broadcast_current = raw_embedding.unsqueeze(1).expand(-1, level_idx, -1)  # [MODIFIED: shared weight w and original feature dependency in GR-HVP]
            dependency_tokens = torch.cat([broadcast_current, prev_raw], dim=-1)  # [MODIFIED: shared weight w and original feature dependency in GR-HVP]
            dependency_scores = torch.einsum("bld,d->bl", dependency_tokens, self.shared_dependency)  # [MODIFIED: shared weight w and original feature dependency in GR-HVP]
            dependency_weights = torch.softmax(dependency_scores, dim=1)  # [MODIFIED: shared weight w and original feature dependency in GR-HVP]
            aggregated = torch.sum(dependency_weights.unsqueeze(-1) * prev_raw, dim=1)  # [MODIFIED FOR ORIGINAL FEATURE AGGREGATION IN GR-HVP]  # [MODIFIED: shared weight w and original feature dependency in GR-HVP]
            updated = raw_embedding + aggregated  # [MODIFIED FOR ORIGINAL FEATURE AGGREGATION IN GR-HVP]  # [MODIFIED: shared weight w and original feature dependency in GR-HVP]
            propagated.append(self.output_norm(updated))  # [MODIFIED FOR ORIGINAL FEATURE AGGREGATION IN GR-HVP]  # [MODIFIED: shared weight w and original feature dependency in GR-HVP]

        return propagated
