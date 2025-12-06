from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

from hgclip.clip import clip

from .hierarchy import (
    HierarchySpec,
    build_graph,
    build_transition,
    enumerate_paths,
    flatten_texts,
)


def _default_transform(train: bool, image_size: int, resize_size: int, mean, std) -> Callable:
    if train:
        return T.Compose(
            [
                T.Resize(resize_size),
                T.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize(mean, std),
            ]
        )
    return T.Compose(
        [
            T.Resize(resize_size),
            T.CenterCrop(image_size),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )


def _resolve_base_dir(root: Path) -> Path:
    root = root.resolve()
    if (root / "meta").exists():
        return root
    if (root / "food-101" / "meta").exists():
        return root / "food-101"
    raise FileNotFoundError(f"Could not locate Food-101 metadata under {root}")


def _load_hierarchy(base_dir: Path) -> Tuple[List[str], List[str]]:
    hierarchy_path = base_dir / "food-101_hierarchy.txt"
    if not hierarchy_path.exists():
        raise FileNotFoundError(f"Hierarchy file not found at {hierarchy_path}")
    fine_to_coarse: Dict[str, str] = {}
    coarse_order: List[str] = []
    with hierarchy_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            fine, coarse = [part.strip() for part in line.split(",", maxsplit=1)]
            fine_to_coarse[fine] = coarse
            if coarse not in coarse_order:
                coarse_order.append(coarse)
    fine_names = sorted(fine_to_coarse.keys())
    return coarse_order, fine_names, fine_to_coarse


def build_food101_hierarchy(base_dir: Path) -> HierarchySpec:
    coarse_names, fine_names, fine_to_coarse = _load_hierarchy(base_dir)
    coarse_to_idx = {name: idx for idx, name in enumerate(coarse_names)}

    fine_to_coarse_idx: List[int] = []
    for fine in fine_names:
        coarse = fine_to_coarse.get(fine)
        if coarse is None:
            raise KeyError(f"Missing coarse label for fine class '{fine}'")
        fine_to_coarse_idx.append(coarse_to_idx[coarse])

    root_texts = ["a photo of food"]
    coarse_texts = [f"a photo of {name}" for name in coarse_names]
    fine_texts = [f"a photo of {name.replace('_', ' ')}" for name in fine_names]
    level_texts = [root_texts, coarse_texts, fine_texts]
    node_texts, level_node_ids = flatten_texts(level_texts)

    token_ids = clip.tokenize(node_texts)

    level_ids: List[int] = (
        [0] * len(root_texts)
        + [1] * len(coarse_texts)
        + [2] * len(fine_texts)
    )
    total_nodes = len(node_texts)
    edges: List[Tuple[int, int]] = []

    coarse_offset = len(root_texts)
    fine_offset = coarse_offset + len(coarse_texts)

    # root -> coarse
    for coarse_idx in range(len(coarse_texts)):
        edges.append((0, coarse_offset + coarse_idx))

    coarse_to_children: Dict[int, List[int]] = {idx: [] for idx in range(len(coarse_texts))}
    paths: List[List[int]] = []
    for fine_idx, fine_name in enumerate(fine_names):
        coarse_idx = fine_to_coarse_idx[fine_idx]
        coarse_to_children.setdefault(coarse_idx, []).append(fine_idx)
        edges.append((coarse_offset + coarse_idx, fine_offset + fine_idx))
        paths.append([coarse_idx, fine_idx])

    graph = build_graph(edges, num_nodes=total_nodes, level_ids=level_ids)
    transition = build_transition(
        coarse_to_children,
        parent_size=len(coarse_texts),
        child_size=len(fine_texts),
    )

    return HierarchySpec(
        graph=graph,
        level_ids=torch.tensor(level_ids, dtype=torch.long),
        token_ids=token_ids,
        node_texts=node_texts,
        level_node_ids=level_node_ids,
        class_levels=[1, 2],
        transitions=[transition],
        paths=enumerate_paths(paths),
        class_names=[coarse_names, fine_names],
        leaf_to_parent=torch.tensor(fine_to_coarse_idx, dtype=torch.long),
    )


def _load_split_list(meta_dir: Path, split: str) -> Dict[str, List[str]]:
    json_path = meta_dir / f"{split}.json"
    if not json_path.exists():
        raise FileNotFoundError(f"Split file not found: {json_path}")
    import json

    split_dict = json.loads(json_path.read_text(encoding="utf-8"))
    return split_dict


@dataclass
class HierarchicalSample:
    image: torch.Tensor
    labels: torch.Tensor
    path: torch.Tensor
    index: int


class Food101HierarchyDataset(Dataset):
    """
    Food-101 dataset with two-level hierarchy: coarse -> fine class.
    """

    def __init__(
        self,
        root: str,
        split: str,
        transform: Optional[Callable] = None,
        download: bool = False,
        hierarchy_spec: Optional[HierarchySpec] = None,
        image_size: int = 224,
        resize_size: int = 256,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ) -> None:
        if download:
            raise ValueError("Food-101 does not support programmatic download.")
        split = split.lower()
        if split not in {"train", "val", "test"}:
            raise ValueError("Split must be one of 'train', 'val', or 'test'.")

        base_dir = _resolve_base_dir(Path(root))
        self.images_dir = base_dir / "images"
        meta_dir = base_dir / "meta"
        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images directory not found at {self.images_dir}")

        self.hierarchy_spec = hierarchy_spec or build_food101_hierarchy(base_dir)
        self.fine_to_coarse = self.hierarchy_spec.leaf_to_parent.tolist()
        self.num_levels = len(self.hierarchy_spec.class_levels)
        default_transform = _default_transform(
            train=(split == "train"),
            image_size=image_size,
            resize_size=resize_size,
            mean=mean,
            std=std,
        )
        self.transform = transform or default_transform

        split_dict = _load_split_list(meta_dir, "train" if split in {"train", "val"} else "test")
        if split == "val":
            # val split is handled by outer random_split; keep full train list for consistency
            split_dict = _load_split_list(meta_dir, "train")
        samples: List[Tuple[Path, int, int]] = []
        fine_to_idx = {name: idx for idx, name in enumerate(self.hierarchy_spec.class_names[-1])}
        for fine_name, images in split_dict.items():
            fine_idx = fine_to_idx[fine_name]
            coarse_idx = self.fine_to_coarse[fine_idx]
            for rel_path in images:
                img_path = self.images_dir / f"{rel_path}.jpg"
                samples.append((img_path, coarse_idx, fine_idx))
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img_path, coarse_idx, fine_idx = self.samples[idx]
        with Image.open(img_path) as img:
            image = img.convert("RGB")
        if self.transform:
            image = self.transform(image)
        labels = torch.tensor([coarse_idx, fine_idx], dtype=torch.long)
        path = self.hierarchy_spec.paths[fine_idx]
        return {
            "image": image,
            "labels": labels,
            "path": path,
            "index": idx,
        }
