"""Shared setup for the unit tests. Import it first in every test file: `import support`.

It sets dummy configuration, blocks the network (a test that reaches AWS fails loudly) and
builds small fixture images in memory. Run all tests: python -I -m unittest discover -s tests -v
"""

import io
import os
import socket
import sys
import types
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

for name, value in {
    "AWS_REGION": "eu-north-1", "AWS_DEFAULT_REGION": "eu-north-1",
    "AWS_ACCESS_KEY_ID": "test", "AWS_SECRET_ACCESS_KEY": "test", "AWS_EC2_METADATA_DISABLED": "true",
    "BUCKET_NAME": "test-images", "VECTOR_BUCKET": "test-vectors", "VECTOR_INDEX": "test-index",
}.items():
    os.environ[name] = value


_real_connect = socket.socket.connect


def _no_network(sock, address, *args, **kwargs):
    if isinstance(address, tuple) and address[0] in ("127.0.0.1", "::1"):   # asyncio on Windows connects a local socket pair
        return _real_connect(sock, address, *args, **kwargs)
    raise AssertionError("unit tests must not use the network")


socket.socket.connect = _no_network

from PIL import Image

ODAIBA = {1: "N", 2: (35.0, 37.0, 52.68), 3: "E", 4: (139.0, 46.0, 40.0)}   # Odaiba, Tokyo


def jpeg_bytes(gps: dict | None = None) -> bytes:
    exif = Image.Exif()
    if gps:
        exif.get_ifd(0x8825).update(gps)
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), "red").save(buffer, "JPEG", exif=exif)
    return buffer.getvalue()


def s3_object(data: bytes, metadata: dict | None = None) -> dict:
    """What s3.get_object returns for the given bytes."""
    return {"Body": mock.Mock(read=lambda: data), "Metadata": metadata or {}}


def _fake_clip_encoder():
    """A stand-in for clip_encoder: the real one loads the CLIP model at import."""
    fake = types.ModuleType("common.clip_encoder")
    fake.warm_up_images = fake.warm_up_text = lambda: None
    fake.embed_images = lambda images: [[0.0] * 512 for _ in images]
    fake.embed_text = lambda text: [0.0] * 512
    sys.modules.setdefault("common.clip_encoder", fake)


def import_indexer():
    _fake_clip_encoder()
    from indexing import indexer
    return indexer


def import_app():
    _fake_clip_encoder()
    from search import app
    return app


def import_service():
    _fake_clip_encoder()
    from search import service
    return service


def loaded_image(gps: dict | None = None, s3_metadata: dict | None = None):
    """A LoadedImage of a small red picture, as image_store.load_image returns it."""
    from common.image_store import LoadedImage
    return LoadedImage(Image.new("RGB", (64, 48), "red"), gps or {}, s3_metadata or {})


def sqs_event(*bodies) -> dict:
    """An SQS event whose messages carry S3 notifications: (event_name, key) pairs, one message per body."""
    import json
    records = [{"eventName": name, "s3": {"bucket": {"name": "b"}, "object": {"key": key}}} for name, key in bodies]
    return {"Records": [{"messageId": "1", "body": json.dumps({"Records": records})}]}
