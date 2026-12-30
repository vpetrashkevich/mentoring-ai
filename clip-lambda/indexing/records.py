"""The records written to the index: image key + vector + metadata (and the place of the photo)."""

from datetime import UTC, datetime

from common import config, image_store, vector_store
from indexing import geotag


def build_records(keys: list[str], loaded: list[image_store.LoadedImage], vectors: list[list[float]]) -> list[dict]:
    """Records for a batch, each with the photo's place (lat, lon, country, place) when it can be found.
    A photo without a new place keeps the one already in the index: writing a record replaces the old one."""
    places = [geotag.locate_photo(key, item) for key, item in zip(keys, loaded)]
    kept = vector_store.get_geo([key for key, place in zip(keys, places) if not place])
    return [to_record(key, vector, place or kept.get(key)) for key, vector, place in zip(keys, vectors, places)]


def to_record(key: str, vector: list[float], place: dict | None = None) -> dict:
    """One S3 Vectors record: image key + vector + metadata for filters (folder, model, time, optional place)."""
    return {
        "key": key,
        "data": {"float32": vector},
        "metadata": {
            "folder": key.rpartition("/")[0],
            "model": config.MODEL_ID,
            "indexed_at": datetime.now(UTC).isoformat(timespec="seconds"),
            **(place or {}),
        },
    }
