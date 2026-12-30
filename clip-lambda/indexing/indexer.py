"""Index images from S3 into S3 Vectors.

Run locally:  podman run ... --entrypoint python3 clip-lambda:latest -m indexing.indexer 5/ [--force]
Run in Lambda:  CMD = indexing.indexer.lambda_handler, event {"prefix": "5/", "force": false}

Running it again is safe: images that are already indexed are skipped,
so an interrupted indexing run simply continues on the next run.
"""

import json
import logging
import sys
from collections.abc import Callable
from itertools import batched
from typing import Any

from common import clip_encoder, config, image_store, runtime, vector_store
from indexing import events, records

logger = logging.getLogger()
runtime.setup_logging(config.LOG_LEVEL)

# Stop when less than a minute is left before the Lambda timeout
SAFETY_MARGIN_MS = 60_000

# --- Cold start ---
runtime.require("BUCKET_NAME", "VECTOR_BUCKET", "VECTOR_INDEX")
clip_encoder.warm_up_images()


def lambda_handler(event: dict, context: Any) -> dict:
    prefix = event.get("prefix", config.S3_PREFIX)
    force = bool(event.get("force", False))
    return index_prefix(prefix, force, time_left_ms=context.get_remaining_time_in_millis)

def index_batch(keys: tuple[str, ...]) -> tuple[int, int]:
    """Load the images, embed them and write the records of one batch. Return (indexed, invalid)."""
    loaded_keys, loaded = image_store.load_images(config.BUCKET_NAME, keys)
    vectors = clip_encoder.embed_images([item.pixels for item in loaded])
    vector_store.put_vectors(records.build_records(loaded_keys, loaded, vectors))
    return len(loaded_keys), len(keys) - len(loaded_keys)


def index_keys(keys: list[str]) -> tuple[int, int]:
    """Index the keys in batches. Return (indexed, invalid)."""
    indexed = invalid = 0
    for key_batch in batched(keys, config.BATCH_SIZE):
        done, bad = index_batch(key_batch)
        indexed += done
        invalid += bad
    return indexed, invalid

def sqs_handler(event: dict, context: Any) -> dict:
    created, removed = events.image_changes(event)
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

        done, bad = index_batch(key_batch)
        indexed += done
        invalid += bad
        logger.info("Indexed %d / %d", indexed + invalid, len(todo))

    remaining = len(todo) - indexed - invalid
    return {"prefix": prefix, "found": len(all_keys), "indexed": indexed,
            "invalid": invalid, "remaining": remaining, "done": remaining == 0}


if __name__ == "__main__":
    # Local run without a Lambda emulator: time is not limited
    runtime.setup_logging(config.LOG_LEVEL, "%(asctime)s %(levelname)s %(message)s")
    args = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    result = index_prefix(
        prefix=args[0] if args else config.S3_PREFIX,
        force="--force" in sys.argv,
        time_left_ms=lambda: float("inf"),
    )
    print(json.dumps(result, indent=2))