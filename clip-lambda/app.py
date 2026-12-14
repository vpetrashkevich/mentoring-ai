"""AWS Lambda: поиск картинок по текстовому запросу (CLIP).

Шаг 2: логика прежняя (перебор всех картинок), но через общие модули.
На шаге 4 rank_images заменится запросом в S3 Vectors.
"""

import json
import logging
from typing import Any


import clip_encoder
import config
import image_store
import vector_store

logger = logging.getLogger()
logger.setLevel(config.LOG_LEVEL)

# --- Холодный старт: проверяем конфигурацию и загружаем модели один раз ---
config.require("BUCKET_NAME", "VECTOR_INDEX")
clip_encoder.warm_up_text()



def lambda_handler(event: dict, context: Any) -> dict:
    """Принимает {"query": "..."} и возвращает TOP_K самых похожих картинок."""
    try:
        query = parse_query(event)
    except ValueError as exc:
        return response(400, {"error": str(exc)})

    try:
        # image_keys = list(image_store.list_image_keys(config.BUCKET_NAME, config.S3_PREFIX))
        # if not image_keys:
        #     return response(404, {"error": f"No images in s3://{config.BUCKET_NAME}/{config.S3_PREFIX}"})

        # logger.info("Ranking %d images for query %r", len(image_keys), query)
        query_vector = clip_encoder.embed_text(query)
        
        # results = sorted(
        #     vector_store.query(query_vector, config.TOP_K), 
        #     key=lambda r: r["similarity"], 
        #     reverse=True)
        results = vector_store.query(query_vector, config.TOP_K)
        return response(200, {"query": query, "results": results})
    except Exception:
        logger.exception("Failed to process query %r", query)
        return response(500, {"error": "Internal server error"})


def parse_query(event: dict) -> str:
    """Достаёт query из event: body строкой (API Gateway), dict или прямой вызов."""
    body = event.get("body", event) or {}
    if isinstance(body, str):
        body = json.loads(body)  # JSONDecodeError наследуется от ValueError

    query = str(body.get("query", "")).strip()
    if not query:
        raise ValueError("Field 'query' is required")
    return query


def rank_images(query: str) -> list[dict]:
    """Считает близость каждой картинки к запросу и сортирует по убыванию."""
    query_vector = clip_encoder.embed_text(query)

    results = vector_store.query(query_vector, 5)
    # for batch_number, key_batch in enumerate(batched(image_keys, config.BATCH_SIZE), start=1):
    #     keys, images = image_store.load_images(config.BUCKET_NAME, key_batch)
    #     for key, image_vector in zip(keys, clip_encoder.embed_images(images)):
    #         results.append({"image": key, "similarity": dot(query_vector, image_vector)})
    #     logger.info("Processed batch %d (%d images so far)", batch_number, len(results))

    return sorted(results, key=lambda r: r["similarity"], reverse=True)


def dot(a: list[float], b: list[float]) -> float:
    """Скалярное произведение. Для нормализованных векторов это косинусная близость."""
    return sum(x * y for x, y in zip(a, b))


def response(status_code: int, body: dict) -> dict:
    return {
        "statusCode": status_code,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body, ensure_ascii=False),
    }