from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset

from hgclip.clip import clip

from .hierarchy import (
    HierarchySpec,
    build_graph,
    build_transition,
    enumerate_paths,
    flatten_texts,
)


IMAGENET_SUBSETS: Tuple[str, ...] = ("living17", "entity30", "nonliving26", "entity13")
_HIER_SUBDIR = "imagenet_class_hierarchy"
_VALID_DOMAINS = {"source", "target"}


def _sanitize_label(name: str) -> str:
    tokens = name.replace("_", " ").replace("-", " ").split(",")
    sanitized = " ".join(token.strip() for token in tokens if token.strip())
    return sanitized or name


def _hierarchy_dir(root: Path) -> Path:
    return root / _HIER_SUBDIR


def _load_json_list(path: Path) -> Dict[int, List[str]]:
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    return {int(k): v for k, v in raw.items()}


def _load_label_names(root: Path, subset: str) -> Tuple[List[str], List[str]]:
    label_path = _hierarchy_dir(root) / f"{subset}_label_names.json"
    raw = _load_json_list(label_path)
    fine_entries = sorted(raw.items(), key=lambda kv: kv[0])
    fine_names: List[str] = []
    synsets: List[str] = []
    for _, payload in fine_entries:
        if isinstance(payload, list):
            if len(payload) >= 3:
                synsets.append(str(payload[1]))
                fine_names.append(str(payload[2]))
            elif payload:
                synsets.append(str(payload[0]))
                fine_names.append(str(payload[-1]))
        else:
            synsets.append(str(payload))
            fine_names.append(str(payload))
    return fine_names, synsets


def _load_super_names(root: Path, subset: str) -> List[str]:
    super_path = _hierarchy_dir(root) / f"{subset}_super_names.json"
    raw = _load_json_list(super_path)
    super_entries = sorted(raw.items(), key=lambda kv: kv[0])
    return [str(entry[1]) for entry in super_entries]


def _load_tree(root: Path, subset: str) -> Sequence[Sequence[int]]:
    tree_path = _hierarchy_dir(root) / f"{subset}_tree.json"
    if not tree_path.exists():
        return []
    with tree_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _split_file(root: Path, subset: str, split: str, domain: str) -> Path:
    split = split.lower()
    domain = domain.lower()
    if domain not in _VALID_DOMAINS:
        raise ValueError(f"domain must be one of {_VALID_DOMAINS}, got '{domain}'")
    filename = f"{subset}_{split}_{domain}.txt"
    file_path = _hierarchy_dir(root) / filename
    if not file_path.exists():
        raise FileNotFoundError(
            f"[Error] Missing {subset} {split} mapping file ({domain}) at {file_path}"
        )
    return file_path


def _load_samples(root: Path, subset: str, split: str, domain: str) -> List[Tuple[Path, int, int]]:
    file_path = _split_file(root, subset, split, domain)
    samples: List[Tuple[Path, int, int]] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 3:
                raise ValueError(f"Invalid mapping entry '{line}' in {file_path}")
            rel_path, fine_str, super_str = parts
            abs_path = root / rel_path
            samples.append((abs_path, int(fine_str), int(super_str)))
    if not samples:
        raise ValueError(f"No samples found for subset={subset} split={split}")
    return samples


def _infer_fine_to_super(root: Path, subset: str, num_fine: int) -> List[int]:
    mapping: Dict[int, int] = {}
    for split in ("train", "val"):
        for domain in _VALID_DOMAINS:
            file_path = _hierarchy_dir(root) / f"{subset}_{split}_{domain}.txt"
            if not file_path.exists():
                continue
            with file_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    rel_path, fine_str, super_str = line.split()
                    fine_idx = int(fine_str)
                    super_idx = int(super_str)
                    previous = mapping.setdefault(fine_idx, super_idx)
                    if previous != super_idx:
                        raise ValueError(
                            f"Inconsistent super label for fine id {fine_idx} in {subset}: "
                            f"{previous} vs {super_idx} (path={rel_path})"
                        )
    if len(mapping) < num_fine:
        missing = [idx for idx in range(num_fine) if idx not in mapping]
        raise ValueError(f"Incomplete fine->super mapping for {subset}: missing {missing[:5]}")
    ordered = [mapping[idx] for idx in range(num_fine)]
    return ordered


@lru_cache(maxsize=16)
def _load_subset_metadata(root: str, subset: str) -> Dict[str, object]:
    base_root = Path(root).expanduser().resolve()
    fine_names, _ = _load_label_names(base_root, subset)
    super_names = _load_super_names(base_root, subset)
    tree = _load_tree(base_root, subset)
    fine_to_super = _infer_fine_to_super(base_root, subset, num_fine=len(fine_names))
    hierarchy_spec = build_imagenet_subset_hierarchy(
        fine_names=fine_names,
        super_names=super_names,
        fine_to_super=fine_to_super,
    )
    return {
        "fine_names": fine_names,
        "super_names": super_names,
        "tree": tree,
        "fine_to_super": fine_to_super,
        "hierarchy_spec": hierarchy_spec,
    }


def build_imagenet_subset_hierarchy(
    *,
    fine_names: Sequence[str],
    super_names: Sequence[str],
    fine_to_super: Sequence[int],
) -> HierarchySpec:
    root_texts = ["a photo of an object"]
    coarse_texts = [f"a photo of { _sanitize_label(name) }" for name in super_names]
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
    for fine_idx, parent_idx in enumerate(fine_to_super):
        parent_node = coarse_offset + parent_idx
        child_node = fine_offset + fine_idx
        edges.append((parent_node, child_node))
        coarse_to_children[parent_idx].append(fine_idx)

    paths: List[List[int]] = [[fine_to_super[fine_idx], fine_idx] for fine_idx in range(len(fine_texts))]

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
        class_names=[list(super_names), list(fine_names)],
        leaf_to_parent=torch.tensor(fine_to_super, dtype=torch.long),
    )
    return spec


class HierarchicalImageNetSubsetDataset(Dataset):
    """
    Dataset wrapper for hierarchical ImageNet Breeds subsets (Living17, Entity30, etc.).
    """

    # [Added: hierarchical ImageNet subset support]
    def __init__(
        self,
        *,
        root: str,
        split: str,
        subset: str,
        transform=None,
        hierarchy_spec: HierarchySpec | None = None,
        download: bool = False,
        domain: str = "source",
    ) -> None:
        del download  # unused, preserved for API compatibility
        self.root = Path(root).expanduser()
        self.split = split.lower()
        self.name = subset.lower()
        # [Added: hierarchical ImageNet subset support]
        self.domain = domain.lower()
        if self.domain not in _VALID_DOMAINS:
            raise ValueError(f"domain must be one of {_VALID_DOMAINS}, got '{domain}'")
        if self.split not in {"train", "val"}:
            raise ValueError(f"split must be 'train' or 'val' for {self.name}")

        metadata = _load_subset_metadata(str(self.root), self.name)
        self.fine_names: List[str] = metadata["fine_names"]  # type: ignore[assignment]
        self.super_names: List[str] = metadata["super_names"]  # type: ignore[assignment]
        self.tree = metadata["tree"]  # type: ignore[assignment]
        self.fine_to_super: List[int] = metadata["fine_to_super"]  # type: ignore[assignment]
        self.hierarchy_spec: HierarchySpec = hierarchy_spec or metadata["hierarchy_spec"]  # type: ignore[assignment]
        self.num_levels = len(self.hierarchy_spec.class_levels)

        self.samples = _load_samples(self.root, self.name, self.split, self.domain)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        path, fine_label, super_label = self.samples[idx]
        if not path.exists():
            raise FileNotFoundError(f"Image not found for subset {self.name}: {path}")
        with Image.open(path) as handle:
            image = handle.convert("RGB")
        if self.transform:
            image = self.transform(image)
        labels = torch.tensor([super_label, fine_label], dtype=torch.long)
        path_tensor = self.hierarchy_spec.paths[fine_label]
        return {
            "image": image,
            "labels": labels,
            "path": path_tensor,
            "index": idx,
            "fine_label": torch.tensor(fine_label, dtype=torch.long),
            "super_label": torch.tensor(super_label, dtype=torch.long),
        }


def _resolve_data_root(root: str | Path) -> Path:
    return Path(root).expanduser()


def _ensure_transform(transform):
    return transform


def _subset_split_name(split: str) -> str:
    split = split.lower()
    if split not in {"train", "val"}:
        raise ValueError("split must be 'train' or 'val'")
    return split


def _resolve_dataset_kwargs(root: str, transform, split: str) -> Dict[str, object]:
    return {
        "root": root,
        "transform": transform,
        "split": _subset_split_name(split),
    }


def get_imagenet_hierarchical_dataset(name: str, data_path: str, transform, split: str, domain: str = "source"):
    """
    通用加载器：用于 Living17 / Entity30 / NonLiving26 / Entity13
    """

    # [Added: hierarchical ImageNet subset support]
    resolved_root = _resolve_data_root(data_path)
    kwargs = _resolve_dataset_kwargs(str(resolved_root), transform, split)
    return HierarchicalImageNetSubsetDataset(subset=name.lower(), domain=domain, **kwargs)


__all__ = [
    "HierarchicalImageNetSubsetDataset",
    "build_imagenet_subset_hierarchy",
    "get_imagenet_hierarchical_dataset",
    "IMAGENET_SUBSETS",
]
