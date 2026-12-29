"""Reading images from a regular S3 bucket."""

import io
import logging
import warnings
from collections.abc import Iterator
from dataclasses import dataclass

from botocore.exceptions import ClientError
from PIL import Image, UnidentifiedImageError

from common import aws
from common.config import IMAGE_EXTENSIONS

_s3 = aws.client("s3", max_attempts=10)

logger = logging.getLogger(__name__)


@dataclass
class LoadedImage:
    pixels: Image.Image   # RGB, what the encoder and Bedrock get
    gps: dict             # the EXIF GPS block (empty if there is none); pixels carry no EXIF
    s3_metadata: dict     # the S3 object's user metadata, e.g. {"landmark": "Nagoya Castle"}


def load_images(bucket: str, keys) -> tuple[list[str], list[LoadedImage]]:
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
    """Iterate over the image keys in the bucket (page by page, works past 1000 objects)."""
    options = {}
    while True:   # by hand, not with a paginator: a paginator would keep the client from before a credentials retry
        page = _s3.list_objects_v2(Bucket=bucket, Prefix=prefix, **options)
        for obj in page.get("Contents", []):
            if obj["Key"].lower().endswith(IMAGE_EXTENSIONS):
                yield obj["Key"]
        if not page.get("IsTruncated"):
            return
        options = {"ContinuationToken": page["NextContinuationToken"]}


def to_jpeg(pixels: Image.Image) -> bytes:
    """The picture as it is sent to Bedrock: at most 1024 px, JPEG quality 85, no EXIF (so no GPS leaves the account)."""
    copy = pixels.copy()
    copy.thumbnail((1024, 1024))
    buffer = io.BytesIO()
    copy.save(buffer, "JPEG", quality=85)
    return buffer.getvalue()


def load_image(bucket: str, key: str) -> LoadedImage:
    obj = _s3.get_object(Bucket=bucket, Key=key)
    image = Image.open(io.BytesIO(obj["Body"].read()))
    try:
        gps = dict(image.getexif().get_ifd(0x8825))   # EXIF GPS block
    except Exception:   # noqa: BLE001  shortcut: a damaged EXIF block of any kind only costs the photo its place
        gps = {}
    return LoadedImage(image.convert("RGB"), gps, obj.get("Metadata", {}))
