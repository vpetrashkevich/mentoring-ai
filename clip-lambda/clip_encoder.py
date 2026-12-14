"""Векторы CLIP для текста и картинок.

Это единственное место, где считаются векторы. Индексатор и поиск обязаны
использовать этот модуль: если векторы картинок и запросов считаются
по-разному, поиск возвращает мусор без всякой ошибки.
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

from config import MODEL_PATH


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
    """Загрузить текстовую модель заранее (на холодном старте, а не на первом запросе)."""
    _text_encoder()


def warm_up_images() -> None:
    _image_encoder()


def _normalize(vectors: torch.Tensor) -> torch.Tensor:
    return vectors / vectors.norm(dim=-1, keepdim=True)


@torch.inference_mode()
def embed_text(text: str) -> list[float]:
    """Текст → вектор из 512 чисел."""
    model, tokenizer = _text_encoder()
    inputs = tokenizer([text], padding=True, truncation=True, return_tensors="pt")
    return _normalize(model(**inputs).text_embeds)[0].tolist()


@torch.inference_mode()
def embed_images(images: list[Image.Image]) -> list[list[float]]:
    """Пачка картинок → список векторов, по одному на картинку, в том же порядке."""
    if not images:
        return []
    model, processor = _image_encoder()
    inputs = processor(images=images, return_tensors="pt")
    return _normalize(model(**inputs).image_embeds).tolist()