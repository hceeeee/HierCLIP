from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import torch

try:  # pragma: no cover - optional dependency
    import dgl  # type: ignore
except Exception:  # pragma: no cover - fallback when DGL is unavailable
    class _DummyGraph:
        def __init__(self, num_nodes: int):
            self.num_nodes = num_nodes
            self.ndata: Dict[str, torch.Tensor] = {}

        def to(self, device):
            return self

    class _DGLFallback:
        DGLGraph = _DummyGraph

        def graph(self, edges, num_nodes: int):
            src, dst = edges
            graph = self.DGLGraph(num_nodes)
            graph.edges = (src, dst)
            return graph

        def to_bidirected(self, graph, copy_ndata: bool = False):
            return graph

    dgl = _DGLFallback()  # type: ignore


@dataclass
class HierarchySpec:
    graph: dgl.DGLGraph
    level_ids: torch.Tensor
    token_ids: torch.Tensor
    node_texts: List[str]
    level_node_ids: List[torch.Tensor]
    class_levels: List[int]
    transitions: List[torch.Tensor]
    paths: torch.Tensor
    class_names: List[List[str]]
    leaf_to_parent: torch.Tensor
    root_level: int = 0


def build_graph(
    edges: Sequence[Tuple[int, int]],
    num_nodes: int,
    level_ids: Sequence[int],
) -> dgl.DGLGraph:
    src, dst = zip(*edges) if edges else ([], [])
    graph = dgl.graph((torch.tensor(src), torch.tensor(dst)), num_nodes=num_nodes)
    graph = dgl.to_bidirected(graph, copy_ndata=False)
    graph.ndata["level"] = torch.tensor(level_ids, dtype=torch.long)
    return graph


def build_transition(parent_to_children: Dict[int, List[int]], parent_size: int, child_size: int) -> torch.Tensor:
    mat = torch.zeros(parent_size, child_size, dtype=torch.float32)
    for parent_idx, children in parent_to_children.items():
        if not children:
            continue
        mat[parent_idx, children] = 1.0 / len(children)
    return mat


def enumerate_paths(paths: Sequence[Sequence[int]]) -> torch.Tensor:
    return torch.tensor(paths, dtype=torch.long)


def flatten_texts(level_texts: Sequence[Sequence[str]]) -> Tuple[List[str], List[torch.Tensor]]:
    texts: List[str] = []
    level_indices: List[torch.Tensor] = []
    offset = 0
    for level in level_texts:
        texts.extend(level)
        indices = torch.arange(offset, offset + len(level))
        level_indices.append(indices)
        offset += len(level)
    return texts, level_indices
