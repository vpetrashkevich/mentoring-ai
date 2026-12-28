"""Reading images from a regular S3 bucket."""

import logging
import io
import warnings
from typing import Iterator

from common.config import IMAGE_EXTENSIONS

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
            with warnings.catch_warnings():
                # Pillow only warns between 1x and 2x the pixel limit and then decodes the whole image, which can run the Lambda out of memory
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                images.append(load_image(bucket,key))
            loaded_keys.append(key)
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning):   # the bomb error is not an OSError
            logger.warning('Skipping %s as not a valid or too large image', key)
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "NoSuchKey":
                raise                      # other S3 errors matter, do not hide them
            logger.warning("Skipping %s: object no longer exists", key)
    return loaded_keys, images

def list_image_keys(bucket: str, prefix: str = "") -> Iterator[str]:
    """Iterate over the image keys in the bucket (paginated, works past 1000 objects)."""
    paginator = _s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            if obj["Key"].lower().endswith(IMAGE_EXTENSIONS):
                yield obj["Key"]


def load_image(bucket: str, key: str) -> Image.Image:
    obj = _s3.get_object(Bucket=bucket, Key=key)
    image = Image.open(io.BytesIO(obj["Body"].read()))
    try:
        gps = dict(image.getexif().get_ifd(0x8825))   # EXIF GPS block
    except Exception:   # shortcut: a damaged EXIF block of any kind only costs the photo its place
        gps = {}
    rgb = image.convert("RGB")
    # Kept on the image for geotag.locate_photo (pixels are converted, EXIF is not carried over)
    rgb.info["exif_gps"] = gps
    rgb.info["s3_metadata"] = obj.get("Metadata", {})
    return rgb
