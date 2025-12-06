from __future__ import annotations

from typing import Iterable

import torch
import torch.nn.functional as F

from hgclip.clip import clip


def load_clip_model(backbone: str, device: str = "cpu", jit: bool = False):
    """
    Loads a CLIP model using the upstream HGCLIP vendored package.
    """
    model, preprocess = clip.load(backbone, device=device, jit=jit)
    return model, preprocess


def tokenize_texts(texts: Iterable[str]) -> torch.Tensor:
    """
    Tokenizes an iterable of strings using the CLIP tokenizer.
    """
    return clip.tokenize(list(texts))


def encode_texts(clip_model, token_ids: torch.Tensor) -> torch.Tensor:
    """
    Encodes tokenised prompts with the CLIP text encoder and normalises them.
    """
    device = next(clip_model.parameters()).device
    token_ids = token_ids.to(device)
    with torch.no_grad():
        text_features = clip_model.encode_text(token_ids)
    return F.normalize(text_features, dim=-1)


def encode_images(clip_model, images: torch.Tensor) -> torch.Tensor:
    """
    Encodes a batch of images with the CLIP image encoder and normalises them.
    """
    with torch.no_grad():
        feats = clip_model.encode_image(images)
    return F.normalize(feats, dim=-1)
