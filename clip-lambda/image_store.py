"""Чтение картинок из обычного S3-бакета."""

import logging
import io
from typing import Iterator

from config import IMAGE_EXTENSIONS

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from PIL import Image, UnidentifiedImageError



_s3 = boto3.client("s3", config=Config(retries={"mode": "standard", "max_attempts": 10}))

logger = logging.getLogger(__name__)


def load_images(bucket: str, keys) -> tuple[list[str], list[Image.Image]]:
    loaded_keys, images = [], []
    for key in keys:
        try:
            images.append(load_image(bucket,key))
            loaded_keys.append(key)
        except (UnidentifiedImageError, OSError):
            logger.warning('Skipping %s as not a valid image', key)
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "NoSuchKey":
                raise                      # остальные ошибки S3 нужны, не скрываем
            logger.warning("Skipping %s: object no longer exists", key)
    return loaded_keys, images

def list_image_keys(bucket: str, prefix: str = "") -> Iterator[str]:
    """Перебирает ключи картинок в бакете (с пагинацией, больше 1000 объектов)."""
    paginator = _s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            if obj["Key"].lower().endswith(IMAGE_EXTENSIONS):
                yield obj["Key"]


def load_image(bucket: str, key: str) -> Image.Image:
    data = _s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    return Image.open(io.BytesIO(data)).convert("RGB")
