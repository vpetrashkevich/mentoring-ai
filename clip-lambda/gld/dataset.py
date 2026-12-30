"""Google Landmarks v2 helpers shared by eval/, geo/ and train/: the label files and the photos of our bucket."""

import csv
import urllib.parse
from collections.abc import Iterator
from pathlib import Path

from common import image_store


def rows(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def list_keys(bucket: str) -> list[str]:
    return sorted(image_store.list_image_keys(bucket))


def landmark_name(category_url: str) -> str:
    return urllib.parse.unquote(category_url.rsplit("Category:", 1)[-1]).replace("_", " ").strip()
