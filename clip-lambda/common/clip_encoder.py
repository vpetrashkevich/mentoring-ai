"""CLIP vectors for text and images.

This is the only place where vectors are computed. The indexer and the search
must both use this module: if image vectors and query vectors are computed
differently, search returns garbage without any error.
"""

from functools import lru_cache

import torch
from PIL import Image
from transformers import (
    CLIPImageProcessor,
    CLIPTextModelWithProjection,
    CLIPTokenizerFast,
    CLIPVisionModelWithProjection,
)

from common.config import MODEL_PATH


@lru_cache(maxsize=1)
def _text_encoder() -> tuple[CLIPTextModelWithProjection, CLIPTokenizerFast]:
    model = CLIPTextModelWithProjection.from_pretrained(MODEL_PATH).eval()
    tokenizer = CLIPTokenizerFast.from_pretrained(MODEL_PATH)
    return model, tokenizer


@lru_cache(maxsize=1)
def _image_encoder() -> tuple[CLIPVisionModelWithProjection, CLIPImageProcessor]:
    model = CLIPVisionModelWithProjection.from_pretrained(MODEL_PATH).eval()
    processor = CLIPImageProcessor.from_pretrained(MODEL_PATH)
    return model, processor


def warm_up_text() -> None:
    """Load the text model ahead of time (at cold start, not on the first request)."""
    _text_encoder()


def warm_up_images() -> None:
    _image_encoder()


def _normalize(vectors: torch.Tensor) -> torch.Tensor:
    return vectors / vectors.norm(dim=-1, keepdim=True)


@torch.inference_mode()
def embed_text(text: str) -> list[float]:
    """Text -> a vector of 512 numbers."""
    model, tokenizer = _text_encoder()
    inputs = tokenizer([text], padding=True, truncation=True, return_tensors="pt")
    return _normalize(model(**inputs).text_embeds)[0].tolist()


@torch.inference_mode()
def embed_images(images: list[Image.Image]) -> list[list[float]]:
    """A batch of images -> a list of vectors, one per image, in the same order."""
    if not images:
        return []
    model, processor = _image_encoder()
    inputs = processor(images=images, return_tensors="pt")
    return _normalize(model(**inputs).image_embeds).tolist()