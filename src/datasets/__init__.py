from functools import partial
from pathlib import Path
from typing import Dict

from .cifar100 import CIFAR100HierarchyDataset, build_cifar100_hierarchy
from .food101 import Food101HierarchyDataset, build_food101_hierarchy
from .fgvc_aircraft import FGVCAircraftHierarchyDataset, build_fgvc_aircraft_hierarchy
from .hierarchy import HierarchySpec
from .imagenet_subsets import (
    HierarchicalImageNetSubsetDataset,
    IMAGENET_SUBSETS,
    build_imagenet_subset_hierarchy,
    get_imagenet_hierarchical_dataset,
)
from .pets import PetsHierarchyDataset, build_pets_hierarchy
from .tieredimagenet import TieredImagenetHierarchyDataset, build_tieredimagenet_hierarchy

# --- [NEW] tieredImageNet support via learn2learn ---
DATASET_REGISTRY: Dict[str, Dict[str, object]] = {
    "cifar100": {
        "dataset_cls": CIFAR100HierarchyDataset,
        "hierarchy_builder": build_cifar100_hierarchy,
        "defaults": {
            "root": "./data/cifar100",
            "image_size": 224,
            "resize_size": 256,
            "mean": [0.5071, 0.4867, 0.4408],
            "std": [0.2675, 0.2565, 0.2761],
            "val_split": 0.1,
        },
    },
    "tieredimagenet": {
        "dataset_cls": TieredImagenetHierarchyDataset,
        "hierarchy_builder": build_tieredimagenet_hierarchy,
        "defaults": {
            "root": str(Path.home() / "data"),
            "image_size": 224,
            "resize_size": 256,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "val_split": 0.05,
        },
    },
    "pets": {
        "dataset_cls": PetsHierarchyDataset,
        "hierarchy_builder": build_pets_hierarchy,
        "defaults": {
            "root": "./data/pets",
            "image_size": 224,
            "resize_size": 256,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "val_split": 0.1,
            "download": True,
        },
    },
    "food101": {
        "dataset_cls": Food101HierarchyDataset,
        "hierarchy_builder": build_food101_hierarchy,
        "defaults": {
            "root": "./data/food-101/food-101",
            "image_size": 224,
            "resize_size": 256,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "val_split": 0.2,
        },
    },
    "fgvc_aircraft": {
        "dataset_cls": FGVCAircraftHierarchyDataset,
        "hierarchy_builder": build_fgvc_aircraft_hierarchy,
        "defaults": {
            "root": "./data/fgvc-aircraft-2013b",
            "image_size": 224,
            "resize_size": 256,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "val_split": 0.0,
        },
    },
}

IMAGENET_DEFAULTS = {
    "root": "./data/imagenet",
    "image_size": 224,
    "resize_size": 256,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "val_split": 0.0,
    "domain": "source",
}

# [Added: hierarchical ImageNet subset support]
for subset in IMAGENET_SUBSETS:
    DATASET_REGISTRY[subset] = {
        "dataset_cls": partial(HierarchicalImageNetSubsetDataset, subset=subset),
        "hierarchy_builder": None,
        "defaults": dict(IMAGENET_DEFAULTS),
    }


def get_dataset_entry(name: str) -> Dict[str, object]:
    key = name.lower()
    if key not in DATASET_REGISTRY:
        raise ValueError(f"Unsupported dataset '{name}'. Available: {list(DATASET_REGISTRY)}")
    entry = DATASET_REGISTRY[key]
    if entry.get("dataset_cls") is None:
        raise ImportError(f"Dataset '{name}' is not available because its dependencies are missing.")
    return entry


__all__ = [
    "CIFAR100HierarchyDataset",
    "TieredImagenetHierarchyDataset",
    "HierarchicalImageNetSubsetDataset",
    "HierarchySpec",
    "build_cifar100_hierarchy",
    "build_tieredimagenet_hierarchy",
    "build_pets_hierarchy",
    "build_food101_hierarchy",
    "build_fgvc_aircraft_hierarchy",
    "build_imagenet_subset_hierarchy",
    "get_imagenet_hierarchical_dataset",
    "DATASET_REGISTRY",
    "get_dataset_entry",
    "PetsHierarchyDataset",
    "Food101HierarchyDataset",
    "FGVCAircraftHierarchyDataset",
]
