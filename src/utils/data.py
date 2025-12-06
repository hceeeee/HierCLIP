from __future__ import annotations

from typing import Dict, Optional, Tuple

import torchvision.transforms as T

from src.datasets import get_dataset_entry


def dataset_defaults(dataset_name: str) -> Dict[str, object]:
    entry = get_dataset_entry(dataset_name)
    return entry.get("defaults", {})


def resolve_dataset_name(cfg: Dict, override: Optional[str]) -> str:
    dataset_cfg = cfg.setdefault("dataset", {})
    name = override or dataset_cfg.get("name") or "cifar100"
    name = name.lower()
    dataset_cfg["name"] = name
    defaults = dataset_defaults(name)
    for key, value in defaults.items():
        dataset_cfg.setdefault(key, value)
    return name


def build_dataset_transforms(
    cfg: Dict,
    dataset_name: str,
    clip_preprocess=None,
) -> Tuple[Optional[T.Compose], Optional[T.Compose]]:
    model_cfg = cfg.get("model", {})
    training_cfg = cfg.get("training", {})
    augment_cfg = training_cfg.get("augmentations") or {}
    dataset_cfg = cfg.get("dataset", {})
    use_clip = model_cfg.get("use_clip_preprocess", True) and clip_preprocess is not None

    if use_clip:
        base_train = clip_preprocess
        base_eval = clip_preprocess
    else:
        defaults = dataset_defaults(dataset_name)
        image_size = int(dataset_cfg.get("image_size", defaults.get("image_size", 224)))
        resize_size = int(dataset_cfg.get("resize_size", max(image_size + 32, image_size)))
        mean = dataset_cfg.get("mean", defaults.get("mean"))
        std = dataset_cfg.get("std", defaults.get("std"))
        train_ops = [
            T.Resize(resize_size),
            T.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
        eval_ops = [
            T.Resize(resize_size),
            T.CenterCrop(image_size),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
        base_train = T.Compose(train_ops)
        base_eval = T.Compose(eval_ops)

    # --- [UPDATE] dataset-aware transforms & num_classes ---
    preprocess_train = _apply_train_augmentations(base_train, augment_cfg.get("train"))
    return preprocess_train, base_eval


def _apply_train_augmentations(transform, augment_cfg: Optional[Dict]) -> Optional[T.Compose]:
    if transform is None or not isinstance(transform, T.Compose):
        return transform
    cfg = augment_cfg or {}
    ops = list(transform.transforms)

    # Optional mild ColorJitter before ToTensor
    cj_cfg = cfg.get("color_jitter", {})
    if cj_cfg.get("enable", False):
        jitter = T.ColorJitter(
            brightness=float(cj_cfg.get("brightness", 0.1)),
            contrast=float(cj_cfg.get("contrast", 0.1)),
            saturation=float(cj_cfg.get("saturation", 0.1)),
            hue=float(cj_cfg.get("hue", 0.02)),
        )
        inserted = False
        for idx, op in enumerate(ops):
            if isinstance(op, T.ToTensor):
                ops.insert(idx, jitter)
                inserted = True
                break
        if not inserted:
            ops.insert(0, jitter)

    # Random gaussian blur before ToTensor
    blur_cfg = cfg.get("random_gaussian_blur", {})
    if blur_cfg.get("enable", False):
        prob = float(blur_cfg.get("p", 0.3))
        sigma = blur_cfg.get("sigma", [0.5, 1.2])
        if not isinstance(sigma, (list, tuple)) or len(sigma) < 2:
            sigma = [0.5, 1.2]
        blur = T.RandomApply(
            [T.GaussianBlur(kernel_size=3, sigma=(float(sigma[0]), float(sigma[1])))],
            p=max(0.0, min(1.0, prob)),
        )
        inserted = False
        for idx, op in enumerate(ops):
            if isinstance(op, T.ToTensor):
                ops.insert(idx, blur)
                inserted = True
                break
        if not inserted:
            ops.append(blur)

    # Enforce/adjust horizontal flip probability
    hf_cfg = cfg.get("horizontal_flip", {})
    if hf_cfg.get("enable", True):
        want_p = float(hf_cfg.get("p", 0.5))
        found = False
        for i, op in enumerate(ops):
            if isinstance(op, T.RandomHorizontalFlip):
                ops[i] = T.RandomHorizontalFlip(p=want_p)
                found = True
                break
        if not found:
            ops.insert(0, T.RandomHorizontalFlip(p=want_p))

    return T.Compose(ops)
