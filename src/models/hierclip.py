from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Dict, List, Sequence

try:  # pragma: no cover - optional dependency
    import dgl  # type: ignore
except Exception:  # pragma: no cover - fallback to lightweight stub
    dgl = import_module("src.datasets.hierarchy").dgl  # type: ignore
import torch
import torch.nn as nn
import torch.nn.functional as F

from .text_hrhvp import TextHRHVP
from .similarity import SimilarityHead
from .visual_hierarchy import VisualHierarchicalAttention

try:
    from hgclip.clip.model import ModifiedResNet, VisionTransformer
except ImportError:  # pragma: no cover - fallback when hgclip is not available
    ModifiedResNet = VisionTransformer = None  # type: ignore[misc,assignment]


@dataclass
class HierCLIPConfig:
    aggregator_in_dim: int
    aggregator_hidden_dim: int
    aggregator_out_dim: int
    aggregator_layers: int
    aggregator_heads: int
    aggregator_dropout: float
    aggregator_activation: str = "elu"
    dynamic_tree_dim: int | None = None  # retained for backwards compatibility; no longer used by AHW


class HierCLIP(nn.Module):
    """
    HierCLIP model integrating CLIP encoders with hierarchical graph aggregation,
    dynamic weighting, and per-level similarity heads.
    """

    def __init__(
        self,
        clip_model,
        hierarchy_spec,
        config: HierCLIPConfig,
    ) -> None:
        super().__init__()
        self.clip_model = clip_model
        self.graph: dgl.DGLGraph = hierarchy_spec.graph
        self.register_buffer("level_ids", hierarchy_spec.level_ids.long(), persistent=False)
        self.register_buffer("node_token_ids", hierarchy_spec.token_ids.long(), persistent=False)
        self.level_node_ids: List[torch.Tensor] = [ids.long() for ids in hierarchy_spec.level_node_ids]
        self.class_levels: List[int] = hierarchy_spec.class_levels
        self.transition_matrices: List[torch.Tensor] = [
            mat.clone().detach() for mat in hierarchy_spec.transitions
        ]
        self.register_buffer("paths", hierarchy_spec.paths.clone().detach(), persistent=False)
        device = next(self.clip_model.parameters()).device
        with torch.no_grad():
            token_ids = self.node_token_ids.to(device)
            text_features = self.clip_model.encode_text(token_ids)
            text_features = F.normalize(text_features.float(), dim=-1)
        self.register_buffer("node_text_features", text_features.cpu(), persistent=False)
        feature_dim = self.node_text_features.shape[1]
        if config.aggregator_in_dim != feature_dim or config.aggregator_out_dim != feature_dim:
            raise ValueError(
                "Aggregator input/output dimensions must match CLIP text embedding dimension."
            )

        unique_levels = torch.unique(self.level_ids, sorted=True).tolist()
        self.class_level_indices = [unique_levels.index(lvl) for lvl in self.class_levels]

        out_dim = config.aggregator_out_dim
        self.aggregator = TextHRHVP(
            in_dim=config.aggregator_in_dim,
            hidden_dim=config.aggregator_hidden_dim,
            out_dim=out_dim,
            num_layers=config.aggregator_layers,
            num_heads=config.aggregator_heads,
            dropout=config.aggregator_dropout,
            activation=config.aggregator_activation,
        )
        visual_feature_dim = self._resolve_visual_feature_dim()
        num_levels = len(self.class_level_indices)
        visual_heads = max(1, config.aggregator_heads)
        if out_dim % visual_heads != 0:
            visual_heads = 1
        self.visual_hierarchy = VisualHierarchicalAttention(
            num_levels=num_levels,
            feature_dim=visual_feature_dim,
            embed_dim=out_dim,
            num_heads=visual_heads,
        )
        self.similarity_head = SimilarityHead(
            embed_dim=out_dim, num_levels=len(self.class_level_indices)
        )

    def _prepare_graph(self, device: torch.device):
        graph = self.graph.to(device)
        level_ids = self.level_ids.to(device)
        node_features = self.node_text_features.to(device)
        return graph, level_ids, node_features

    def _resolve_visual_feature_dim(self) -> int:
        visual = getattr(self.clip_model, "visual", None)
        if visual is None or not hasattr(visual, "output_dim"):
            raise AttributeError("The CLIP visual encoder must expose `output_dim`.")
        return int(getattr(visual, "output_dim"))

    def _gather_level_embeddings(self, level_embeddings: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Selects embeddings corresponding to the classification levels.
        """
        return [level_embeddings[idx] for idx in self.class_level_indices]

    def _extract_visual_feature_map(self, images: torch.Tensor) -> torch.Tensor:
        visual = getattr(self.clip_model, "visual", None)
        if visual is None:
            raise AttributeError("clip_model must expose a `visual` module.")

        if ModifiedResNet is not None and isinstance(visual, ModifiedResNet):
            feature_map = self._extract_resnet_feature_map(visual, images)
        elif VisionTransformer is not None and isinstance(visual, VisionTransformer):
            feature_map = self._extract_vit_feature_map(visual, images)
        else:
            raise TypeError(f"Unsupported CLIP visual module: {type(visual).__name__}")

        return feature_map.float()

    def _extract_resnet_feature_map(self, visual: "ModifiedResNet", images: torch.Tensor) -> torch.Tensor:
        x = images.type(visual.conv1.weight.dtype)
        x = visual.relu(visual.bn1(visual.conv1(x)))
        x = visual.relu(visual.bn2(visual.conv2(x)))
        x = visual.relu(visual.bn3(visual.conv3(x)))
        x = visual.avgpool(x)
        x = visual.layer1(x)
        x = visual.layer2(x)
        x = visual.layer3(x)
        x = visual.layer4(x)

        bsz, channels, height, width = x.shape
        tokens = x.reshape(bsz, channels, height * width).permute(0, 2, 1)  # [B, N, C]

        proj = visual.attnpool.c_proj
        tokens = torch.matmul(tokens, proj.weight.t())
        if proj.bias is not None:
            tokens = tokens + proj.bias

        return tokens

    def _extract_vit_feature_map(self, visual: "VisionTransformer", images: torch.Tensor) -> torch.Tensor:
        x = images.type(visual.conv1.weight.dtype)
        x = visual.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)  # [B, N, width]

        cls_token = visual.class_embedding.to(x.dtype)
        cls_token = cls_token.expand(x.shape[0], -1).unsqueeze(1)
        x = torch.cat([cls_token, x], dim=1)

        pos_embed = visual.positional_embedding.to(x.dtype)
        x = x + pos_embed

        if getattr(visual, "VPT_shallow", False):
            visual_ctx = visual.VPT.to(x.dtype).expand(x.shape[0], -1, -1)
            x = torch.cat([x, visual_ctx], dim=1)

        x = visual.ln_pre(x)
        x = x.permute(1, 0, 2)
        x = visual.transformer(x)
        x = x.permute(1, 0, 2)
        x = visual.ln_post(x)

        if visual.proj is not None:
            x = x @ visual.proj

        num_patches = visual.positional_embedding.shape[0] - 1
        return x[:, 1 : 1 + num_patches, :]

    def forward(self, images: torch.Tensor) -> Dict[str, object]:
        device = images.device
        graph, level_ids, node_features = self._prepare_graph(device)

        feature_map = self._extract_visual_feature_map(images)
        visual_level_embeddings = self.visual_hierarchy(feature_map)

        node_repr, per_level_embeddings = self.aggregator(graph, node_features, level_ids)
        class_level_embeddings = self._gather_level_embeddings(per_level_embeddings)

        logits_per_level = self.similarity_head(visual_level_embeddings, class_level_embeddings)

        return {
            "logits_per_level": logits_per_level,
            "node_embeddings": node_repr,
            "per_level_embeddings": per_level_embeddings,
        }

    @property
    def temperatures(self) -> torch.Tensor:
        return self.similarity_head.temperatures

    def get_transition_matrices(self) -> Sequence[torch.Tensor]:
        return self.transition_matrices
