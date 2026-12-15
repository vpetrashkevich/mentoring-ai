"""AWS Lambda: поиск картинок по текстовому запросу (CLIP + S3 Vectors).

GET отдаёт страницу, POST {"query": "..."} возвращает TOP_K картинок.
Если индекс не уверен в ответе, кандидатов проверяет Bedrock (fallback.py).
"""

import json
import logging
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config

import clip_encoder
import config
import fallback
import vector_store

logger = logging.getLogger()
logger.setLevel(config.LOG_LEVEL)

# --- Холодный старт: проверяем конфигурацию и загружаем модель один раз ---
config.require("BUCKET_NAME", "VECTOR_BUCKET", "VECTOR_INDEX")
clip_encoder.warm_up_text()

PAGE = (Path(__file__).parent / "index.html").read_text(encoding="utf-8")
_s3 = boto3.client("s3", config=Config(signature_version="s3v4"))


def lambda_handler(event: dict, context: Any) -> dict:
    if event.get("requestContext", {}).get("http", {}).get("method") == "GET":
        return {"statusCode": 200, "headers": {"Content-Type": "text/html; charset=utf-8"}, "body": PAGE}

    try:
        query = parse_query(event)
    except ValueError as exc:
        return response(400, {"error": str(exc)})

    try:
        results, source, confident = search(query)
    except Exception:
        logger.exception("Failed to process query %r", query)
        return response(500, {"error": "Internal server error"})

    for result in results:
        result["url"] = presign(result["image"])
    logger.info("query=%r source=%s results=%s", query, source, [r["image"] for r in results])
    return response(200, {"query": query, "results": results, "source": source, "low_confidence": not confident})


def parse_query(event: dict) -> str:
    """Достаёт query из event: body строкой (Function URL / API Gateway), dict или прямой вызов."""
    body = event.get("body", event) or {}
    if isinstance(body, str):
        body = json.loads(body)  # JSONDecodeError наследуется от ValueError

    query = str(body.get("query", "")).strip()
    if not query:
        raise ValueError("Field 'query' is required")
    if len(query) > 200:
        raise ValueError("Query is too long")
    return query


def search(query: str) -> tuple[list[dict], str, bool]:
    """Возвращает (результаты, источник "index" | "bedrock", уверен ли индекс)."""
    use_fallback = bool(config.FALLBACK_MODEL_ID)
    top_k = max(config.TOP_K, config.FALLBACK_CANDIDATES) if use_fallback else config.TOP_K
    results = vector_store.query(clip_encoder.embed_text(query), top_k)

    confident = bool(results) and results[0]["similarity"] >= config.CONFIDENCE_MIN
    source = "index"
    if not confident and use_fallback:
        try:
            candidates = results[: config.FALLBACK_CANDIDATES]
            by_key = {r["image"]: r for r in candidates}
            results = [by_key[key] for key in fallback.verify(query, candidates)]
            source = "bedrock"
        except Exception:
            logger.exception("Bedrock fallback failed, returning the index results")
    return results[: config.TOP_K], source, confident


def presign(key: str) -> str:
    return _s3.generate_presigned_url(
        "get_object", Params={"Bucket": config.BUCKET_NAME, "Key": key}, ExpiresIn=900)


def response(status_code: int, body: dict) -> dict:
    return {
        "statusCode": status_code,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body, ensure_ascii=False),
    }
