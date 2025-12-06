from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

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


def _read_label_list(path: Path) -> List[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_image_labels(path: Path) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.strip().split(maxsplit=1)
        if len(parts) != 2:
            continue
        pairs.append((parts[0], parts[1]))
    return pairs


def _labels_to_dict(pairs: Sequence[Tuple[str, str]]) -> Dict[str, str]:
    return {k: v for k, v in pairs}


def _resolve_data_dir(root: Path) -> Path:
    data_dir = root / "data"
    if data_dir.exists():
        return data_dir
    if (root / "images").exists():
        return root
    raise FileNotFoundError(f"Could not find FGVC-Aircraft data under {root}")


def _build_label_maps(data_dir: Path) -> Tuple[Dict[str, str], Dict[str, str]]:
    """
    Build variant->family and family->manufacturer mappings using the provided annotations.
    """
    variant_to_family: Dict[str, str] = {}
    family_to_manufacturer: Dict[str, str] = {}
    for split in ["trainval", "test"]:
        variant_pairs = _read_image_labels(data_dir / f"images_variant_{split}.txt")
        family_map = _labels_to_dict(_read_image_labels(data_dir / f"images_family_{split}.txt"))
        manufacturer_map = _labels_to_dict(
            _read_image_labels(data_dir / f"images_manufacturer_{split}.txt")
        )
        for image_id, variant_label in variant_pairs:
            family_label = family_map.get(image_id)
            manufacturer_label = manufacturer_map.get(image_id)
            if family_label is None or manufacturer_label is None:
                continue
            existing_family = variant_to_family.get(variant_label)
            if existing_family is None:
                variant_to_family[variant_label] = family_label
            elif existing_family != family_label:
                raise ValueError(f"Variant '{variant_label}' maps to multiple families.")
            existing_manu = family_to_manufacturer.get(family_label)
            if existing_manu is None:
                family_to_manufacturer[family_label] = manufacturer_label
            elif existing_manu != manufacturer_label:
                raise ValueError(f"Family '{family_label}' maps to multiple manufacturers.")
    return variant_to_family, family_to_manufacturer


def build_fgvc_aircraft_hierarchy(data_dir: Path) -> HierarchySpec:
    manufacturers = _read_label_list(data_dir / "manufacturers.txt")
    families = _read_label_list(data_dir / "families.txt")
    variants = _read_label_list(data_dir / "variants.txt")

    variant_to_family, family_to_manufacturer = _build_label_maps(data_dir)

    manufacturer_to_idx = {name: idx for idx, name in enumerate(manufacturers)}
    family_to_idx = {name: idx for idx, name in enumerate(families)}

    root_texts = ["a photo of an aircraft"]
    manufacturer_texts = [f"a photo of a {name} aircraft" for name in manufacturers]
    family_texts = [f"a photo of a {name} aircraft" for name in families]

    variant_texts: List[str] = []
    variant_family_indices: List[int] = []
    variant_manufacturer_indices: List[int] = []
    for variant in variants:
        family = variant_to_family.get(variant)
        if family is None:
            raise KeyError(f"Missing family mapping for variant '{variant}'")
        manufacturer = family_to_manufacturer.get(family)
        if manufacturer is None:
            raise KeyError(f"Missing manufacturer mapping for family '{family}'")
        variant_family_indices.append(family_to_idx[family])
        variant_manufacturer_indices.append(manufacturer_to_idx[manufacturer])
        variant_texts.append(f"a photo of a {family} {variant}".strip())

    level_texts = [root_texts, manufacturer_texts, family_texts, variant_texts]
    node_texts, level_node_ids = flatten_texts(level_texts)
    token_ids = clip.tokenize(node_texts)
    level_ids: List[int] = (
        [0] * len(root_texts)
        + [1] * len(manufacturer_texts)
        + [2] * len(family_texts)
        + [3] * len(variant_texts)
    )

    total_nodes = len(node_texts)
    edges: List[Tuple[int, int]] = []

    manufacturer_offset = len(root_texts)
    family_offset = manufacturer_offset + len(manufacturer_texts)
    variant_offset = family_offset + len(family_texts)

    # root -> manufacturer
    for manu_idx in range(len(manufacturer_texts)):
        edges.append((0, manufacturer_offset + manu_idx))

    manufacturer_to_children: Dict[int, List[int]] = {idx: [] for idx in range(len(manufacturers))}
    family_to_children: Dict[int, List[int]] = {idx: [] for idx in range(len(families))}
    paths: List[List[int]] = []

    for family_idx, family_name in enumerate(families):
        manu_name = family_to_manufacturer.get(family_name)
        if manu_name is None:
            raise KeyError(f"Family '{family_name}' is missing a manufacturer mapping.")
        manu_idx = manufacturer_to_idx[manu_name]
        manufacturer_to_children.setdefault(manu_idx, []).append(family_idx)
        edges.append((manufacturer_offset + manu_idx, family_offset + family_idx))

    for variant_idx, (family_idx, manu_idx) in enumerate(
        zip(variant_family_indices, variant_manufacturer_indices)
    ):
        edges.append((family_offset + family_idx, variant_offset + variant_idx))
        family_to_children.setdefault(family_idx, []).append(variant_idx)
        paths.append([manu_idx, family_idx, variant_idx])

    graph = build_graph(edges, num_nodes=total_nodes, level_ids=level_ids)
    manufacturer_transition = build_transition(
        manufacturer_to_children, parent_size=len(manufacturers), child_size=len(families)
    )
    family_transition = build_transition(
        family_to_children, parent_size=len(families), child_size=len(variants)
    )

    return HierarchySpec(
        graph=graph,
        level_ids=torch.tensor(level_ids, dtype=torch.long),
        token_ids=token_ids,
        node_texts=node_texts,
        level_node_ids=level_node_ids,
        class_levels=[1, 2, 3],
        transitions=[manufacturer_transition, family_transition],
        paths=enumerate_paths(paths),
        class_names=[manufacturers, families, variants],
        leaf_to_parent=torch.tensor(variant_manufacturer_indices, dtype=torch.long),
    )


@dataclass
class HierarchicalSample:
    image: torch.Tensor
    labels: torch.Tensor
    path: torch.Tensor
    index: int


class FGVCAircraftHierarchyDataset(Dataset):
    """
    FGVC-Aircraft dataset with three-level hierarchy: manufacturer -> family -> variant.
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
            raise ValueError("FGVC-Aircraft does not support programmatic download.")
        split = split.lower()
        if split not in {"train", "val", "test", "trainval"}:
            raise ValueError("Split must be one of 'train', 'val', 'test', or 'trainval'.")

        root_path = Path(root)
        data_dir = _resolve_data_dir(root_path)
        images_dir = data_dir / "images"
        if not images_dir.exists():
            raise FileNotFoundError(f"Images folder not found at {images_dir}")

        default_transform = _default_transform(
            train=(split == "train"),
            image_size=image_size,
            resize_size=resize_size,
            mean=mean,
            std=std,
        )
        self.transform = transform or default_transform
        self.split = split

        self.hierarchy_spec = hierarchy_spec or build_fgvc_aircraft_hierarchy(data_dir)
        self.variant_to_family = self.hierarchy_spec.paths[:, 1].tolist()
        self.variant_to_manufacturer = self.hierarchy_spec.leaf_to_parent.tolist()

        split_name = "trainval" if split == "trainval" else split
        variant_pairs = _read_image_labels(data_dir / f"images_variant_{split_name}.txt")
        family_map = _labels_to_dict(_read_image_labels(data_dir / f"images_family_{split_name}.txt"))
        manufacturer_map = _labels_to_dict(
            _read_image_labels(data_dir / f"images_manufacturer_{split_name}.txt")
        )

        self.samples: List[Tuple[Path, int, int, int]] = []
        variant_names = self.hierarchy_spec.class_names[-1]
        family_names = self.hierarchy_spec.class_names[-2]
        manufacturer_names = self.hierarchy_spec.class_names[-3]
        variant_to_idx = {name: idx for idx, name in enumerate(variant_names)}
        family_to_idx = {name: idx for idx, name in enumerate(family_names)}
        manu_to_idx = {name: idx for idx, name in enumerate(manufacturer_names)}

        for image_id, variant_label in variant_pairs:
            family_label = family_map.get(image_id)
            manufacturer_label = manufacturer_map.get(image_id)
            if family_label is None or manufacturer_label is None:
                raise KeyError(f"Missing family/manufacturer label for image {image_id}")
            variant_idx = variant_to_idx[variant_label]
            family_idx = family_to_idx[family_label]
            manu_idx = manu_to_idx[manufacturer_label]
            img_path = images_dir / f"{image_id}.jpg"
            if not img_path.exists():
                raise FileNotFoundError(f"Image file not found: {img_path}")
            self.samples.append((img_path, manu_idx, family_idx, variant_idx))

        self.num_levels = len(self.hierarchy_spec.class_levels)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img_path, manu_idx, family_idx, variant_idx = self.samples[idx]
        with Image.open(img_path) as img:
            image = img.convert("RGB")
        if self.transform:
            image = self.transform(image)
        labels = torch.tensor([manu_idx, family_idx, variant_idx], dtype=torch.long)
        path = torch.tensor([manu_idx, family_idx, variant_idx], dtype=torch.long)
        return {
            "image": image,
            "labels": labels,
            "path": path,
            "index": idx,
        }
