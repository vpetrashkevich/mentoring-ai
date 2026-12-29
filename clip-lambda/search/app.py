"""AWS Lambda: image search by a text query (CLIP + S3 Vectors).

GET serves the page, POST {"query": "..."} returns the TOP_K images.
The search policy (place first, threshold, Bedrock) is in service.py; this file is the HTTP side.
"""

import json
import logging
from pathlib import Path
from typing import Any

from common import aws, clip_encoder, config, runtime
from search import service

logger = logging.getLogger()
runtime.setup_logging(config.LOG_LEVEL)

# --- Cold start: check the configuration and load the model once ---
runtime.require("BUCKET_NAME", "VECTOR_BUCKET", "VECTOR_INDEX")
clip_encoder.warm_up_text()

PAGE = (Path(__file__).parent / "index.html").read_text(encoding="utf-8")
_s3 = aws.client("s3", signature_version="s3v4")


def lambda_handler(event: dict, context: Any) -> dict:
    if event.get("requestContext", {}).get("http", {}).get("method") == "GET":
        return {"statusCode": 200, "headers": {"Content-Type": "text/html; charset=utf-8"}, "body": PAGE}

    try:
        query = parse_query(event)
    except ValueError as exc:
        return response(400, {"error": str(exc)})

    try:
        found = service.search(query)
    except Exception:
        logger.exception("Failed to process query %r", query)
        return response(500, {"error": "Internal server error"})

    for result in found.results:
        result["url"] = presign(result["image"])
        if "lat" in result:   # rounded to 3 decimals (about 100 m): the URL is public
            result["lat"], result["lon"] = round(result["lat"], 3), round(result["lon"], 3)
    logger.info("query=%r source=%s area=%r results=%s", query, found.source, found.area, [r["image"] for r in found.results])
    return response(200, {"query": query, "results": found.results, "source": found.source, "area": found.area,
                          "approximate": found.approximate, "low_confidence": not found.confident})


def parse_query(event: dict) -> str:
    """Extract the query from the event: body as a string (Function URL / API Gateway), a dict, or a direct call."""
    body = event.get("body", event) or {}
    if isinstance(body, str):
        body = json.loads(body)  # JSONDecodeError is a subclass of ValueError

    query = str(body.get("query", "")).strip()
    if not query:
        raise ValueError("Field 'query' is required")
    if len(query) > 200:
        raise ValueError("Query is too long")
    return query


def presign(key: str) -> str:
    return _s3.generate_presigned_url(
        "get_object", Params={"Bucket": config.BUCKET_NAME, "Key": key}, ExpiresIn=900)


def response(status_code: int, body: dict) -> dict:
    return {
        "statusCode": status_code,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body, ensure_ascii=False),
    }
