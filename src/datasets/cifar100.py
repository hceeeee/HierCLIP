from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
from torchvision.datasets import CIFAR100

from hgclip.clip import clip

from .hierarchy import (
    HierarchySpec,
    build_graph,
    build_transition,
    enumerate_paths,
    flatten_texts,
)


CIFAR100_COARSE_LABELS: List[str] = [
    "aquatic mammals",
    "fish",
    "flowers",
    "food containers",
    "fruit and vegetables",
    "household electrical devices",
    "household furniture",
    "insects",
    "large carnivores",
    "large man-made outdoor things",
    "large natural outdoor scenes",
    "large omnivores & herbivores",
    "medium-sized mammals",
    "non-insect invertebrates",
    "people",
    "reptiles",
    "small mammals",
    "trees",
    "vehicles 1",
    "vehicles 2",
]

CIFAR100_FINE_LABELS: List[str] = [
    "apple",
    "aquarium_fish",
    "baby",
    "bear",
    "beaver",
    "bed",
    "bee",
    "beetle",
    "bicycle",
    "bottle",
    "bowl",
    "boy",
    "bridge",
    "bus",
    "butterfly",
    "camel",
    "can",
    "castle",
    "caterpillar",
    "cattle",
    "chair",
    "chimpanzee",
    "clock",
    "cloud",
    "cockroach",
    "couch",
    "crab",
    "crocodile",
    "cup",
    "dinosaur",
    "dolphin",
    "elephant",
    "flatfish",
    "forest",
    "fox",
    "girl",
    "hamster",
    "house",
    "kangaroo",
    "keyboard",
    "lamp",
    "lawn_mower",
    "leopard",
    "lion",
    "lizard",
    "lobster",
    "man",
    "maple",
    "motorcycle",
    "mountain",
    "mouse",
    "mushroom",
    "oak",
    "orange",
    "orchid",
    "otter",
    "palm",
    "pear",
    "pickup_truck",
    "pine",
    "plain",
    "plate",
    "poppy",
    "porcupine",
    "possum",
    "rabbit",
    "raccoon",
    "ray",
    "road",
    "rocket",
    "rose",
    "sea",
    "seal",
    "shark",
    "shrew",
    "skunk",
    "skyscraper",
    "snail",
    "snake",
    "spider",
    "squirrel",
    "streetcar",
    "sunflower",
    "sweet_pepper",
    "table",
    "tank",
    "telephone",
    "television",
    "tiger",
    "tractor",
    "train",
    "trout",
    "tulip",
    "turtle",
    "wardrobe",
    "whale",
    "willow",
    "wolf",
    "woman",
    "worm",
]

CIFAR100_COARSE_TO_FINE: Dict[str, List[str]] = {
    "aquatic mammals": ["beaver", "dolphin", "otter", "seal", "whale"],
    "fish": ["aquarium_fish", "flatfish", "ray", "shark", "trout"],
    "flowers": ["orchid", "poppy", "rose", "sunflower", "tulip"],
    "food containers": ["bottle", "bowl", "can", "cup", "plate"],
    "fruit and vegetables": ["apple", "mushroom", "orange", "pear", "sweet_pepper"],
    "household electrical devices": ["clock", "keyboard", "lamp", "telephone", "television"],
    "household furniture": ["bed", "chair", "couch", "table", "wardrobe"],
    "insects": ["bee", "beetle", "butterfly", "caterpillar", "cockroach"],
    "large carnivores": ["bear", "leopard", "lion", "tiger", "wolf"],
    "large man-made outdoor things": ["bridge", "castle", "house", "road", "skyscraper"],
    "large natural outdoor scenes": ["cloud", "forest", "mountain", "plain", "sea"],
    "large omnivores & herbivores": ["camel", "cattle", "chimpanzee", "elephant", "kangaroo"],
    "medium-sized mammals": ["fox", "porcupine", "possum", "raccoon", "skunk"],
    "non-insect invertebrates": ["crab", "lobster", "snail", "spider", "worm"],
    "people": ["baby", "boy", "girl", "man", "woman"],
    "reptiles": ["crocodile", "dinosaur", "lizard", "snake", "turtle"],
    "small mammals": ["hamster", "mouse", "rabbit", "shrew", "squirrel"],
    "trees": ["maple", "oak", "palm", "pine", "willow"],
    "vehicles 1": ["bicycle", "bus", "motorcycle", "pickup_truck", "train"],
    "vehicles 2": ["lawn_mower", "rocket", "streetcar", "tank", "tractor"],
}


def _default_transform(train: bool) -> Callable:
    normalize = T.Normalize(mean=[0.5071, 0.4867, 0.4408], std=[0.2675, 0.2565, 0.2761])
    if train:
        return T.Compose(
            [
                T.RandomCrop(32, padding=4),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                normalize,
            ]
        )
    return T.Compose([T.ToTensor(), normalize])


def build_cifar100_hierarchy() -> HierarchySpec:
    root_texts = ["a photo of an object"]
    coarse_texts = [f"a photo of {name}" for name in CIFAR100_COARSE_LABELS]
    fine_texts = [f"a photo of a {name.replace('_', ' ')}" for name in CIFAR100_FINE_LABELS]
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

    fine_label_to_index = {name: idx for idx, name in enumerate(CIFAR100_FINE_LABELS)}
    coarse_to_children: Dict[int, List[int]] = {}
    paths: List[List[int]] = []
    fine_to_coarse_idx: List[int] = [0] * len(CIFAR100_FINE_LABELS)

    for coarse_idx, coarse_name in enumerate(CIFAR100_COARSE_LABELS):
        parent_node = coarse_offset + coarse_idx
        children = []
        for fine_name in CIFAR100_COARSE_TO_FINE[coarse_name]:
            fine_idx = fine_label_to_index[fine_name]
            child_node = fine_offset + fine_idx
            edges.append((parent_node, child_node))
            children.append(fine_idx)
            fine_to_coarse_idx[fine_idx] = coarse_idx
        coarse_to_children[coarse_idx] = children

    for fine_idx in range(len(CIFAR100_FINE_LABELS)):
        paths.append([fine_to_coarse_idx[fine_idx], fine_idx])

    graph = build_graph(edges, num_nodes=total_nodes, level_ids=level_ids)
    transition = build_transition(
        {k: v for k, v in coarse_to_children.items()},
        parent_size=len(CIFAR100_COARSE_LABELS),
        child_size=len(CIFAR100_FINE_LABELS),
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
        class_names=[CIFAR100_COARSE_LABELS, CIFAR100_FINE_LABELS],
        leaf_to_parent=torch.tensor(fine_to_coarse_idx, dtype=torch.long),
    )
    return spec


@dataclass
class HierarchicalSample:
    image: torch.Tensor
    labels: torch.Tensor
    path: torch.Tensor
    index: int


class CIFAR100HierarchyDataset(Dataset):
    """
    Torch dataset wrapper that provides CIFAR-100 samples with hierarchical metadata.
    """

    def __init__(
        self,
        root: str,
        split: str,
        transform: Optional[Callable] = None,
        download: bool = False,
        hierarchy_spec: Optional[HierarchySpec] = None,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError("Split must be one of 'train', 'val', or 'test'.")

        train_flag = split != "test"
        self.base = CIFAR100(root=root, train=train_flag, download=download)
        default_transform = _default_transform(train=(split == "train"))
        self.transform = transform or default_transform
        self.split = split
        self.hierarchy_spec = hierarchy_spec or build_cifar100_hierarchy()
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
