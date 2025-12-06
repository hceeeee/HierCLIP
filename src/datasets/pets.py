from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
from torchvision.datasets import OxfordIIITPet

from hgclip.clip import clip

from .hierarchy import (
    HierarchySpec,
    build_graph,
    build_transition,
    enumerate_paths,
    flatten_texts,
)

# Oxford-IIIT Pets class ordering follows torchvision's dataset definition.
PETS_DEFAULT_CLASSES: Tuple[str, ...] = (
    "Abyssinian",
    "american_bulldog",
    "american_pit_bull_terrier",
    "basset_hound",
    "beagle",
    "Bengal",
    "Birman",
    "Bombay",
    "boxer",
    "British_Shorthair",
    "chihuahua",
    "Egyptian_Mau",
    "english_cocker_spaniel",
    "english_setter",
    "german_shorthaired",
    "great_pyrenees",
    "havanese",
    "japanese_chin",
    "keeshond",
    "leonberger",
    "Maine_Coon",
    "miniature_pinscher",
    "newfoundland",
    "Persian",
    "pomeranian",
    "pug",
    "Ragdoll",
    "Russian_Blue",
    "saint_bernard",
    "samoyed",
    "scottish_terrier",
    "shiba_inu",
    "Siamese",
    "Sphynx",
    "staffordshire_bull_terrier",
    "wheaten_terrier",
    "yorkshire_terrier",
)

CAT_BREEDS = {
    "Abyssinian",
    "Bengal",
    "Birman",
    "Bombay",
    "British_Shorthair",
    "Egyptian_Mau",
    "Maine_Coon",
    "Persian",
    "Ragdoll",
    "Russian_Blue",
    "Siamese",
    "Sphynx",
}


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


def _coarse_index(name: str) -> int:
    return 0 if name in CAT_BREEDS else 1


def build_pets_hierarchy(class_names: Optional[List[str]] = None) -> HierarchySpec:
    """
    Builds a two-level hierarchy: coarse (cat/dog) -> fine breed.
    """
    classes = class_names or list(PETS_DEFAULT_CLASSES)

    root_texts = ["a photo of a pet animal"]
    coarse_texts = ["a photo of a cat", "a photo of a dog"]
    fine_texts = [f"a photo of a {name.replace('_', ' ')}" for name in classes]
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

    # root -> coarse edges
    for coarse_idx in range(len(coarse_texts)):
        edges.append((0, coarse_offset + coarse_idx))

    fine_to_coarse_idx: List[int] = []
    coarse_to_children: Dict[int, List[int]] = {0: [], 1: []}
    paths: List[List[int]] = []

    for fine_idx, class_name in enumerate(classes):
        coarse_idx = _coarse_index(class_name)
        fine_to_coarse_idx.append(coarse_idx)
        coarse_to_children[coarse_idx].append(fine_idx)
        edges.append((coarse_offset + coarse_idx, fine_offset + fine_idx))
        paths.append([coarse_idx, fine_idx])

    graph = build_graph(edges, num_nodes=total_nodes, level_ids=level_ids)
    transition = build_transition(
        coarse_to_children,
        parent_size=len(coarse_texts),
        child_size=len(classes),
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
        class_names=[list(coarse_texts), list(classes)],
        leaf_to_parent=torch.tensor(fine_to_coarse_idx, dtype=torch.long),
    )


@dataclass
class HierarchicalSample:
    image: torch.Tensor
    labels: torch.Tensor
    path: torch.Tensor
    index: int


class PetsHierarchyDataset(Dataset):
    """
    Torch dataset wrapper that provides Oxford-IIIT Pets samples with hierarchical metadata.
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
        if split not in {"train", "val", "test"}:
            raise ValueError("Split must be one of 'train', 'val', or 'test'.")

        base_split = "trainval" if split != "test" else "test"
        self.base = OxfordIIITPet(root=root, split=base_split, target_types="category", download=download)
        class_names = list(self.base.classes)
        self.hierarchy_spec = hierarchy_spec or build_pets_hierarchy(class_names)
        default_transform = _default_transform(
            train=(split == "train"),
            image_size=image_size,
            resize_size=resize_size,
            mean=mean,
            std=std,
        )
        self.transform = transform or default_transform
        self.fine_to_coarse = self.hierarchy_spec.leaf_to_parent.tolist()
        self.num_levels = len(self.hierarchy_spec.class_levels)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        image, fine_label = self.base[idx]
        if self.transform:
            image = self.transform(image)
        fine_label = int(fine_label)
        coarse_label = self.fine_to_coarse[fine_label]
        labels = torch.tensor([coarse_label, fine_label], dtype=torch.long)
        path = self.hierarchy_spec.paths[fine_label]
        return {
            "image": image,
            "labels": labels,
            "path": path,
            "index": idx,
        }
