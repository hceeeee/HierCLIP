from __future__ import annotations

import pickle
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

# --- [NEW] tieredImageNet support via learn2learn ---
try:  # pragma: no cover - optional dependency until tieredImageNet is used
    import learn2learn as l2l
except ImportError:  # pragma: no cover
    l2l = None

from hgclip.clip import clip

from .hierarchy import (
    HierarchySpec,
    build_graph,
    build_transition,
    enumerate_paths,
    flatten_texts,
)


_MODE_MAPPING = {
    "train": "train",
    "val": "validation",
    "validation": "validation",
    "test": "test",
}


def _short_mode(split: str) -> str:
    mapped = _MODE_MAPPING.get(split.lower())
    if mapped is None:
        raise ValueError("split must be train, val, or test for tieredImageNet.")
    return "val" if mapped == "validation" else mapped


@lru_cache(maxsize=8)
def _load_label_metadata(root: str, split: str) -> Dict[str, object]:
    expanded_root = Path(root).expanduser()
    label_path = expanded_root / "tiered-imagenet" / f"{_short_mode(split)}_labels.pkl"
    if not label_path.exists():
        raise FileNotFoundError(
            f"tieredImageNet label file not found at {label_path}. "
            "Run once with download=True to fetch the metadata and images."
        )
    with label_path.open("rb") as handle:
        raw = pickle.load(handle)

    coarse_lookup = raw.get("label_general_str", {})
    coarse_ids = sorted(int(idx) for idx in coarse_lookup.keys())
    coarse_names = [coarse_lookup[idx] for idx in coarse_ids]
    coarse_id_remap = {original: new_idx for new_idx, original in enumerate(coarse_ids)}

    fine_names = list(raw.get("label_specific_str", []))
    fine_labels = raw.get("label_specific")
    general_labels = raw.get("label_general")
    if fine_labels is None or general_labels is None:
        raise ValueError("tieredImageNet labels file missing label arrays.")

    fine_to_coarse: List[int] = [-1] * len(fine_names)
    for fine_idx, general_idx in zip(fine_labels.tolist(), general_labels.tolist()):
        fine_to_coarse[int(fine_idx)] = coarse_id_remap[int(general_idx)]

    if any(idx < 0 for idx in fine_to_coarse):
        missing = [i for i, val in enumerate(fine_to_coarse) if val < 0]
        raise ValueError(f"Failed to map tieredImageNet fine labels to coarse labels: {missing[:5]}")

    metadata = {
        "coarse_names": coarse_names,
        "fine_names": fine_names,
        "fine_to_coarse": fine_to_coarse,
        "coarse_ids": coarse_ids,
    }
    return metadata


def _sanitize_label(label: str) -> str:
    clean = label.replace(",", " ").replace("_", " ").replace("-", " ")
    clean = " ".join(clean.split())
    return clean


def build_tieredimagenet_hierarchy(root: str, split: str = "train") -> HierarchySpec:
    metadata = _load_label_metadata(root, split)
    coarse_names: List[str] = metadata["coarse_names"]
    fine_names: List[str] = metadata["fine_names"]
    fine_to_coarse: List[int] = metadata["fine_to_coarse"]

    root_texts = ["a photo of an object"]
    coarse_texts = [f"a photo of { _sanitize_label(name) }" for name in coarse_names]
    fine_texts = [f"a photo of a { _sanitize_label(name) }" for name in fine_names]
    level_texts = [root_texts, coarse_texts, fine_texts]
    node_texts, level_node_ids = flatten_texts(level_texts)

    token_ids = clip.tokenize(node_texts)

    level_ids: List[int] = (
        [0] * len(root_texts) + [1] * len(coarse_texts) + [2] * len(fine_texts)
    )

    total_nodes = len(node_texts)
    edges: List[Tuple[int, int]] = []

    coarse_offset = len(root_texts)
    fine_offset = coarse_offset + len(coarse_texts)

    for coarse_idx in range(len(coarse_texts)):
        edges.append((0, coarse_offset + coarse_idx))

    coarse_to_children: Dict[int, List[int]] = {idx: [] for idx in range(len(coarse_texts))}
    for fine_idx, parent_idx in enumerate(fine_to_coarse):
        parent_node = coarse_offset + parent_idx
        child_node = fine_offset + fine_idx
        edges.append((parent_node, child_node))
        coarse_to_children[parent_idx].append(fine_idx)

    paths: List[List[int]] = [
        [fine_to_coarse[fine_idx], fine_idx] for fine_idx in range(len(fine_texts))
    ]

    graph = build_graph(edges, num_nodes=total_nodes, level_ids=level_ids)
    transition = build_transition(
        coarse_to_children,
        parent_size=len(coarse_texts),
        child_size=len(fine_texts),
    )

    spec = HierarchySpec(
        graph=graph,
        level_ids=torch.tensor(level_ids, dtype=torch.long),
        token_ids=token_ids,
        node_texts=node_texts,
        level_node_ids=level_node_ids,
        class_levels=[1, 2],
        transitions=[transition],
        paths=enumerate_paths(paths),
        class_names=[coarse_names, fine_names],
        leaf_to_parent=torch.tensor(fine_to_coarse, dtype=torch.long),
    )
    return spec


class TieredImagenetHierarchyDataset(Dataset):
    """
    Dataset wrapper that exposes tieredImageNet samples with hierarchical labels.
    """

    def __init__(
        self,
        root: str,
        split: str,
        transform=None,
        download: bool = False,
        hierarchy_spec: Optional[HierarchySpec] = None,
    ) -> None:
        if l2l is None:  # pragma: no cover - import guard
            raise ImportError(
                "learn2learn is required for tieredImageNet support. "
                "Install it via `pip install learn2learn`."
            )
        if split.lower() not in _MODE_MAPPING:
            raise ValueError("split must be one of {'train', 'val', 'test'}.")

        self.root = str(Path(root).expanduser())
        self.split = split.lower()
        self.transform = transform

        mode = _MODE_MAPPING[self.split]
        self.base = l2l.vision.datasets.TieredImagenet(
            root=self.root,
            download=download,
            mode=mode,
            transform=transform,
        )

        self.metadata = _load_label_metadata(self.root, self.split)
        self.hierarchy_spec = hierarchy_spec or build_tieredimagenet_hierarchy(
            self.root,
            split=self.split,
        )
        self.fine_to_coarse = torch.tensor(self.metadata["fine_to_coarse"], dtype=torch.long)
        self.num_levels = len(self.hierarchy_spec.class_levels)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        image, fine_label = self.base[idx]
        fine_label = int(fine_label)
        coarse_label = int(self.fine_to_coarse[fine_label])
        labels = torch.tensor([coarse_label, fine_label], dtype=torch.long)
        path = self.hierarchy_spec.paths[fine_label]
        return {
            "image": image,
            "labels": labels,
            "path": path,
            "index": idx,
        }
