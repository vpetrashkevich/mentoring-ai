"""Index images from S3 into S3 Vectors.

Run locally:  podman run ... --entrypoint python3 clip-lambda:latest -m indexing.indexer 5/ [--force]
Run in Lambda:  CMD = indexing.indexer.lambda_handler, event {"prefix": "5/", "force": false}

Running it again is safe: images that are already indexed are skipped,
so an interrupted indexing run simply continues on the next run.
"""

import json
import logging
import sys
from datetime import datetime, timezone
from itertools import batched
from typing import Any, Callable
from urllib.parse import unquote_plus

from common import clip_encoder
from common import config
from indexing import geotag
from common import image_store
from common import vector_store

logger = logging.getLogger()
logger.setLevel(config.LOG_LEVEL)
# At DEBUG these two print every signed AWS request, including the temporary access token: never let them talk.
for noisy in ("botocore", "urllib3"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

# Stop when less than a minute is left before the Lambda timeout
SAFETY_MARGIN_MS = 60_000

# --- Cold start ---
config.require("BUCKET_NAME", "VECTOR_BUCKET", "VECTOR_INDEX")
clip_encoder.warm_up_images()


def lambda_handler(event: dict, context: Any) -> dict:
    prefix = event.get("prefix", config.S3_PREFIX)
    force = bool(event.get("force", False))
    return index_prefix(prefix, force, time_left_ms=context.get_remaining_time_in_millis)

def index_keys(keys: list[str]) -> tuple[int, int]:
    """Index the keys in batches. Return (indexed, invalid)."""
    indexed = invalid = 0
    for key_batch in batched(keys, config.BATCH_SIZE):
        loaded_keys, images = image_store.load_images(config.BUCKET_NAME, key_batch)
        vectors = clip_encoder.embed_images(images)
        vector_store.put_vectors(build_records(loaded_keys, images, vectors))
        indexed += len(loaded_keys)
        invalid += len(key_batch) - len(loaded_keys)
    return indexed, invalid

def message_records(message: dict) -> list:
    """S3 records of one SQS message. A body that is not an S3 notification cannot succeed on retry:
    it is skipped (and logged by id), so it does not fail the whole batch."""
    try:
        records = json.loads(message["body"]).get("Records", [])   # s3:TestEvent has no Records field
    except (ValueError, AttributeError):                          # not JSON, or JSON that is not an object
        records = None
    if not isinstance(records, list):
        logger.warning("Skipping message %s: body is not an S3 notification", message.get("messageId"))
        return []
    return records


def sqs_handler(event: dict, context: Any) -> dict:
    created, removed = {}, {}          # dicts instead of sets: they keep the order
    for message in event["Records"]:
        for record in message_records(message):
            key = unquote_plus(record["s3"]["object"]["key"])
            if not key.lower().endswith(image_store.IMAGE_EXTENSIONS):
                continue                               # placeholder "folder" objects like "5/" and non-images
            if record["eventName"].startswith("ObjectRemoved"):
                removed[key] = None
            elif record["eventName"].startswith("ObjectCreated"):
                created[key] = None

    indexed, invalid = index_keys(list(created))
    vector_store.delete_vectors(list(removed))
    logger.info("Indexed %d, invalid %d, deleted %d", indexed, invalid, len(removed))
    return {"indexed": indexed, "invalid": invalid, "deleted": len(removed)}

def index_prefix(prefix: str, force: bool, time_left_ms: Callable[[], float]) -> dict:
    all_keys = list(image_store.list_image_keys(config.BUCKET_NAME, prefix))
    already_indexed = set() if force else vector_store.existing_keys()
    todo = [key for key in all_keys if key not in already_indexed]
    logger.info("Found %d images, %d already indexed, %d to index",
                len(all_keys), len(all_keys) - len(todo), len(todo))

    indexed = invalid = 0
    for key_batch in batched(todo, config.BATCH_SIZE):
        if time_left_ms() < SAFETY_MARGIN_MS:
            logger.warning("Stopping early: Lambda timeout is close, run again to continue")
            break

        keys, images = image_store.load_images(config.BUCKET_NAME, key_batch)
        vectors = clip_encoder.embed_images(images)
        vector_store.put_vectors(build_records(keys, images, vectors))

        indexed += len(keys)
        invalid += len(key_batch) - len(keys)
        logger.info("Indexed %d / %d", indexed + invalid, len(todo))

    remaining = len(todo) - indexed - invalid
    return {"prefix": prefix, "found": len(all_keys), "indexed": indexed,
            "invalid": invalid, "remaining": remaining, "done": remaining == 0}


def build_records(keys: list[str], images: list, vectors: list[list[float]]) -> list[dict]:
    """Records for a batch, each with the photo's place (lat, lon, country, place) when it can be found.
    A photo without a new place keeps the one already in the index: writing a record replaces the old one."""
    places = [geotag.locate_photo(key, image) for key, image in zip(keys, images)]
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
            "indexed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **(place or {}),
        },
    }


if __name__ == "__main__":
    # Local run without a Lambda emulator: time is not limited
    logging.basicConfig(level=config.LOG_LEVEL, format="%(asctime)s %(levelname)s %(message)s")
    args = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    result = index_prefix(
        prefix=args[0] if args else config.S3_PREFIX,
        force="--force" in sys.argv,
        time_left_ms=lambda: float("inf"),
    )
    print(json.dumps(result, indent=2))