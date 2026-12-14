"""Индексация картинок из S3 в S3 Vectors.

Запуск локально:  podman run ... --entrypoint python3 clip-lambda:latest indexer.py 5/ [--force]
Запуск в Lambda:  CMD = indexer.lambda_handler, event {"prefix": "5/", "force": false}

Повторный запуск безопасен: уже проиндексированные картинки пропускаются,
поэтому прерванная индексация просто продолжается со следующего запуска.
"""

import json
import logging
import sys
from datetime import datetime, timezone
from itertools import batched
from typing import Any, Callable
from urllib.parse import unquote_plus

import clip_encoder
import config
import image_store
import vector_store

logger = logging.getLogger()
logger.setLevel(config.LOG_LEVEL)

# Остановиться, когда до таймаута Lambda осталось меньше минуты
SAFETY_MARGIN_MS = 60_000

# --- Холодный старт ---
config.require("BUCKET_NAME", "VECTOR_BUCKET", "VECTOR_INDEX")
clip_encoder.warm_up_images()


def lambda_handler(event: dict, context: Any) -> dict:
    prefix = event.get("prefix", config.S3_PREFIX)
    force = bool(event.get("force", False))
    return index_prefix(prefix, force, time_left_ms=context.get_remaining_time_in_millis)

def index_keys(keys: list[str]) -> tuple[int, int]:
    """Индексирует ключи пачками. Возвращает (проиндексировано, битых)."""
    indexed = invalid = 0
    for key_batch in batched(keys, config.BATCH_SIZE):
        loaded_keys, images = image_store.load_images(config.BUCKET_NAME, key_batch)
        vectors = clip_encoder.embed_images(images)
        vector_store.put_vectors([to_record(k, v) for k, v in zip(loaded_keys, vectors)])
        indexed += len(loaded_keys)
        invalid += len(key_batch) - len(loaded_keys)
    return indexed, invalid

def sqs_handler(event: dict, context: Any) -> dict:
    created, removed = {}, {}          # словари вместо set: сохраняют порядок
    for message in event["Records"]:
        body = json.loads(message["body"])
        for record in body.get("Records", []):        # у s3:TestEvent поля Records нет
            key = unquote_plus(record["s3"]["object"]["key"])
            if not key.lower().endswith(image_store.IMAGE_EXTENSIONS):
                continue                               # папки-заглушки "5/" и не-картинки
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
        vector_store.put_vectors([to_record(key, vector) for key, vector in zip(keys, vectors)])

        indexed += len(keys)
        invalid += len(key_batch) - len(keys)
        logger.info("Indexed %d / %d", indexed + invalid, len(todo))

    remaining = len(todo) - indexed - invalid
    return {"prefix": prefix, "found": len(all_keys), "indexed": indexed,
            "invalid": invalid, "remaining": remaining, "done": remaining == 0}


def to_record(key: str, vector: list[float]) -> dict:
    """Одна запись для S3 Vectors: ключ картинки + вектор + метаданные для будущих фильтров."""
    return {
        "key": key,
        "data": {"float32": vector},
        "metadata": {
            "folder": key.rpartition("/")[0],
            "model": config.MODEL_ID,
            "indexed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    }


if __name__ == "__main__":
    # Локальный запуск без эмулятора Lambda: времени не ограничено
    logging.basicConfig(level=config.LOG_LEVEL, format="%(asctime)s %(levelname)s %(message)s")
    args = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    result = index_prefix(
        prefix=args[0] if args else config.S3_PREFIX,
        force="--force" in sys.argv,
        time_left_ms=lambda: float("inf"),
    )
    print(json.dumps(result, indent=2))